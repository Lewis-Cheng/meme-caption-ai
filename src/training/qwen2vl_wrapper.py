"""
Qwen2-VL Model Wrapper with LoRA/QLoRA Integration
Handles model loading, LoRA configuration, and preprocessing
Memory-optimized for 8GB GPU
"""
import os
import gc
import torch
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from qwen_vl_utils import process_vision_info

# Force single-threaded loading to prevent OOM
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Qwen2VLLoRAWrapper:
    """Wrapper for Qwen2-VL with LoRA fine-tuning support"""
    
    def __init__(self, model_config, lora_config=None):
        """
        Initialize Qwen2-VL with LoRA configuration
        
        Args:
            model_config: Model configuration dict
            lora_config: LoRA configuration dict (optional)
        """
        self.model_name = model_config['model_name']
        self.use_qlora = model_config.get('load_in_4bit', False)
        self.torch_dtype = getattr(torch, model_config.get('torch_dtype', 'bfloat16'))
        
        print(f"🤖 Initializing Qwen2-VL: {self.model_name}")
        print(f"  Quantization: {'4-bit QLoRA' if self.use_qlora else 'Full precision'}")
        
        # Clear memory before loading
        gc.collect()
        torch.cuda.empty_cache()
        
        # HuggingFace authentication
        hf_token = os.getenv('HF_TOKEN', '')
        
        # Set offline mode to use cached files
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        # Load tokenizer and processor from cache
        print("  Loading tokenizer from cache...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            token=hf_token,
            local_files_only=True  # Use cached files only
        )
        print("  Loading processor from cache...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            token=hf_token,
            local_files_only=True  # Use cached files only
        )
        
        # Load model with memory-safe approach
        self.model = self._load_model_safe(model_config)
        
        # Apply LoRA if config provided
        if lora_config:
            self.model = self._apply_lora(lora_config)
        
        print("✅ Model initialized successfully")
    
    def _load_model_safe(self, config):
        """Load model entirely on GPU - no CPU offloading to avoid quantization issues during backward pass"""
        
        print("  Loading entire model to GPU (no CPU offload)...")
        print("  4-bit quantization reduces 15GB model to ~4GB VRAM")
        
        # Clear memory aggressively
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # 4-bit quantization config - NO CPU offload
        bnb_config = None
        if self.use_qlora:
            print("  Configuring 4-bit quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.get('bnb_4bit_quant_type', 'nf4'),
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_use_double_quant=config.get('bnb_4bit_use_double_quant', True),
                # NO CPU offload - causes issues with gradient checkpointing
            )
        
        # HuggingFace authentication
        hf_token = os.getenv('HF_TOKEN', '')
        
        # Load entirely to GPU with device_map='auto'
        model_kwargs = {
            'torch_dtype': self.torch_dtype,
            'trust_remote_code': True,
            'low_cpu_mem_usage': True,
            'device_map': 'auto',  # Let transformers handle optimal placement
            'token': hf_token,
            'local_files_only': True,  # Use cached model files only
        }
        
        if bnb_config:
            model_kwargs['quantization_config'] = bnb_config
        
        print("  Loading model (this takes 2-5 minutes)...")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # Clear memory after loading
        gc.collect()
        torch.cuda.empty_cache()
        
        # Prepare for k-bit training if using quantization
        if self.use_qlora:
            print("  Preparing for QLoRA training...")
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=config.get('gradient_checkpointing', True)
            )
        
        return model
    
    def _apply_lora(self, lora_config):
        """Apply LoRA adapters to model"""
        
        print(f"🔧 Applying LoRA configuration:")
        print(f"  r={lora_config['r']}, alpha={lora_config['lora_alpha']}")
        print(f"  Target modules: {lora_config.get('target_modules', 'auto')}")
        print(f"  Dropout: {lora_config.get('lora_dropout', 0.05)}")
        
        # Create LoRA config
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_config['r'],
            lora_alpha=lora_config['lora_alpha'],
            lora_dropout=lora_config.get('lora_dropout', 0.05),
            target_modules=lora_config.get('target_modules', None),
            bias=lora_config.get('bias', 'none'),
            inference_mode=False
        )
        
        # Apply LoRA
        model = get_peft_model(self.model, peft_config)
        
        # Print trainable parameters
        self._print_trainable_parameters(model)
        
        return model
    
    def _print_trainable_parameters(self, model):
        """Print number of trainable parameters"""
        trainable_params = 0
        all_param = 0
        
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        print(f"\n📊 Parameter Statistics:")
        print(f"  Total parameters: {all_param:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Trainable %: {100 * trainable_params / all_param:.2f}%\n")
    
    def prepare_batch(self, batch, prompt_template):
        """
        Prepare a batch for training
        
        Args:
            batch: Dict with 'image' and 'text' keys
            prompt_template: Instruction prompt template
        
        Returns:
            Processed inputs ready for model
        """
        images = batch['image']
        captions = batch['text']
        
        # Create messages for each sample
        messages_list = []
        for image, caption in zip(images, captions):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt_template}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": caption}
                    ]
                }
            ]
            messages_list.append(messages)
        
        # Apply chat template
        texts = [
            self.processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=False
            )
            for msg in messages_list
        ]
        
        # Process vision info for all samples
        all_image_inputs = []
        for messages in messages_list:
            image_inputs, _ = process_vision_info(messages)
            all_image_inputs.extend(image_inputs)
        
        # Tokenize and process
        inputs = self.processor(
            text=texts,
            images=all_image_inputs if all_image_inputs else None,
            padding=True,
            return_tensors="pt"
        )
        
        return inputs
    
    def generate(self, image, prompt, max_new_tokens=100, temperature=0.7, top_p=0.9):
        """
        Generate caption for an image
        
        Args:
            image: PIL Image
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Generated text
        """
        self.model.eval()
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        image_inputs, _ = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True
            )
        
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        
        output = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        return output
    
    def save_model(self, output_dir):
        """Save LoRA adapters and tokenizer"""
        print(f"💾 Saving model to {output_dir}...")
        
        # Save LoRA adapters
        if hasattr(self.model, 'save_pretrained'):
            self.model.save_pretrained(output_dir)
        
        # Save tokenizer and processor
        self.tokenizer.save_pretrained(output_dir)
        self.processor.save_pretrained(output_dir)
        
        print("✅ Model saved successfully")
    
    def load_adapter(self, adapter_path):
        """Load trained LoRA adapters"""
        from peft import PeftModel
        
        print(f"📥 Loading adapter from {adapter_path}...")
        self.model = PeftModel.from_pretrained(
            self.model,
            adapter_path,
            is_trainable=False
        )
        print("✅ Adapter loaded successfully")


def load_model_from_config(config_path):
    """
    Load model from YAML config file
    
    Args:
        config_path: Path to model_config.yaml
    
    Returns:
        Qwen2VLLoRAWrapper instance
    """
    import yaml
    from pathlib import Path
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_config = config['model']
    lora_config = config['lora']
    
    return Qwen2VLLoRAWrapper(model_config, lora_config)
