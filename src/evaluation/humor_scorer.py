"""
Humor Score Evaluation Module
Evaluates generated captions based on humor/funniness using multiple methods
"""
import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline
)
from typing import List, Dict, Tuple
import re


class HumorScorer:
    """
    Multi-method humor scoring system for meme captions
    
    Methods:
    1. Sentiment-based humor (unexpected positive/negative contrast)
    2. Incongruity detection (semantic mismatch between image and text)
    3. Pattern-based humor (meme format detection)
    4. Length and complexity metrics
    5. Optional: Fine-tuned humor classifier (if available)
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # Load sentiment analyzer for emotional contrast detection
        try:
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                device=0 if device == 'cuda' else -1
            )
        except:
            print("⚠️ Warning: Could not load sentiment analyzer")
            self.sentiment_analyzer = None
        
        # Common meme patterns that indicate humor
        self.meme_patterns = [
            r"when (you|i|they|he|she)",  # "when you..." format
            r"nobody:?$",  # Nobody: format
            r"^pov:?",  # POV: format
            r"^me:?",  # Me: format
            r"^everyone:?",  # Everyone: format
            r"that moment when",
            r"be like",
            r"trying to",
            r"waiting for",
            r"\*.*\*",  # Actions in asterisks
            r"^the:?",  # The X: format
        ]
        
        self.meme_pattern_regex = re.compile(
            '|'.join(self.meme_patterns),
            re.IGNORECASE
        )
    
    def score_humor(
        self,
        caption: str,
        reference_caption: str = None,
        image_description: str = None
    ) -> Dict[str, float]:
        """
        Score a caption for humor using multiple methods
        
        Args:
            caption: Generated caption to score
            reference_caption: Original caption (if available)
            image_description: Description of the image content (optional)
            
        Returns:
            Dictionary with individual scores and overall humor score
        """
        scores = {}
        
        # 1. Meme format detection (0-1)
        scores['format_score'] = self._score_meme_format(caption)
        
        # 2. Length appropriateness (0-1)
        scores['length_score'] = self._score_length(caption)
        
        # 3. Sentiment intensity (0-1)
        scores['sentiment_score'] = self._score_sentiment_intensity(caption)
        
        # 4. Unexpectedness/surprise (0-1)
        scores['surprise_score'] = self._score_unexpectedness(caption)
        
        # 5. Punctuation variety (exclamations, questions) (0-1)
        scores['punctuation_score'] = self._score_punctuation(caption)
        
        # 6. Informality markers (slang, internet speak) (0-1)
        scores['informality_score'] = self._score_informality(caption)
        
        # If reference caption is available, compare styles
        if reference_caption:
            scores['style_match_score'] = self._score_style_match(caption, reference_caption)
        
        # Compute weighted overall humor score
        weights = {
            'format_score': 0.25,
            'sentiment_score': 0.15,
            'surprise_score': 0.20,
            'length_score': 0.10,
            'punctuation_score': 0.10,
            'informality_score': 0.20,
        }
        
        overall_score = sum(
            scores[key] * weights[key] 
            for key in weights.keys() 
            if key in scores
        )
        
        scores['humor_score'] = overall_score
        
        return scores
    
    def _score_meme_format(self, caption: str) -> float:
        """Score based on presence of common meme formats"""
        caption_lower = caption.lower()
        
        # Check for meme pattern matches
        if self.meme_pattern_regex.search(caption_lower):
            return 1.0
        
        # Check for other humor indicators
        humor_indicators = [
            "literally",
            "basically",
            "honestly",
            "actually",
            "meanwhile",
            "imagine",
            "guys",
            "bruh",
            "lol",
            "lmao",
            "fr",
            "ngl"
        ]
        
        for indicator in humor_indicators:
            if indicator in caption_lower:
                return 0.7
        
        return 0.3
    
    def _score_length(self, caption: str) -> float:
        """Score based on appropriate meme caption length"""
        word_count = len(caption.split())
        char_count = len(caption)
        
        # Ideal meme caption: 5-20 words, 30-150 characters
        if 5 <= word_count <= 20 and 30 <= char_count <= 150:
            return 1.0
        elif 3 <= word_count <= 25 and 20 <= char_count <= 200:
            return 0.8
        elif word_count < 3 or word_count > 30:
            return 0.3
        else:
            return 0.6
    
    def _score_sentiment_intensity(self, caption: str) -> float:
        """Score based on emotional intensity (humor often has strong sentiment)"""
        if not self.sentiment_analyzer:
            # Fallback: count emotional words
            emotional_words = [
                'hate', 'love', 'angry', 'sad', 'happy', 'excited',
                'terrified', 'amazing', 'terrible', 'awesome', 'awful'
            ]
            caption_lower = caption.lower()
            emotion_count = sum(1 for word in emotional_words if word in caption_lower)
            return min(emotion_count / 2, 1.0)
        
        try:
            result = self.sentiment_analyzer(caption[:512])[0]
            # Higher confidence in any sentiment = more emotional intensity
            return result['score']
        except:
            return 0.5
    
    def _score_unexpectedness(self, caption: str) -> float:
        """Score based on unexpected elements (contrasts, surprises)"""
        caption_lower = caption.lower()
        
        # Words indicating unexpected situations
        unexpected_words = [
            'but', 'however', 'suddenly', 'actually', 'literally',
            'somehow', 'apparently', 'supposedly', 'allegedly',
            'wait', 'hold up', 'wtf', 'bruh', 'what', 'why'
        ]
        
        score = 0.0
        for word in unexpected_words:
            if word in caption_lower:
                score += 0.3
        
        # Check for contrast patterns
        if any(pattern in caption_lower for pattern in ['but ', ' vs ', ' or ']):
            score += 0.3
        
        return min(score, 1.0)
    
    def _score_punctuation(self, caption: str) -> float:
        """Score based on expressive punctuation"""
        exclamation_count = caption.count('!')
        question_count = caption.count('?')
        ellipsis_count = caption.count('...')
        
        # Expressive punctuation often signals humor
        score = 0.0
        
        if exclamation_count >= 1:
            score += 0.4
        if question_count >= 1:
            score += 0.3
        if ellipsis_count >= 1:
            score += 0.2
        
        # Too many is spammy
        if exclamation_count > 3 or question_count > 2:
            score *= 0.5
        
        return min(score, 1.0)
    
    def _score_informality(self, caption: str) -> float:
        """Score based on informal/internet language markers"""
        caption_lower = caption.lower()
        
        informal_markers = [
            "lol", "lmao", "lmfao", "rofl",
            "bruh", "bro", "dude", "guys",
            "ngl", "fr", "tbh", "imo", "smh",
            "af", "asf", "lowkey", "highkey",
            "gonna", "wanna", "gotta", "kinda",
            "yeah", "nah", "yup", "nope",
        ]
        
        marker_count = sum(1 for marker in informal_markers if marker in caption_lower)
        
        # Lack of capitalization at start (casual)
        if caption and caption[0].islower():
            marker_count += 1
        
        # Typos/casual spelling (optional - be careful)
        # Check for repeated letters (e.g., "sooo", "noooo")
        if re.search(r'(\w)\1{2,}', caption_lower):
            marker_count += 0.5
        
        return min(marker_count / 3, 1.0)
    
    def _score_style_match(self, caption: str, reference: str) -> float:
        """Score how well caption matches reference style"""
        # Simple style matching based on length and format similarity
        cap_words = len(caption.split())
        ref_words = len(reference.split())
        
        # Length similarity
        length_ratio = min(cap_words, ref_words) / max(cap_words, ref_words)
        
        # Format similarity (both have exclamations, questions, etc.)
        cap_has_exclaim = '!' in caption
        ref_has_exclaim = '!' in reference
        cap_has_question = '?' in caption
        ref_has_question = '?' in reference
        
        format_match = 0.0
        if cap_has_exclaim == ref_has_exclaim:
            format_match += 0.5
        if cap_has_question == ref_has_question:
            format_match += 0.5
        
        return (length_ratio + format_match) / 2
    
    def batch_score(
        self,
        captions: List[str],
        reference_captions: List[str] = None
    ) -> List[Dict[str, float]]:
        """Score multiple captions in batch"""
        results = []
        
        for i, caption in enumerate(captions):
            ref = reference_captions[i] if reference_captions else None
            scores = self.score_humor(caption, reference_caption=ref)
            results.append(scores)
        
        return results
    
    def get_average_scores(self, score_dicts: List[Dict[str, float]]) -> Dict[str, float]:
        """Compute average scores from a list of score dictionaries"""
        if not score_dicts:
            return {}
        
        avg_scores = {}
        all_keys = set()
        for d in score_dicts:
            all_keys.update(d.keys())
        
        for key in all_keys:
            values = [d.get(key, 0.0) for d in score_dicts]
            avg_scores[key] = np.mean(values)
        
        return avg_scores


# Convenience function
def score_caption_humor(caption: str, reference: str = None) -> float:
    """Quick function to get humor score for a single caption"""
    scorer = HumorScorer()
    scores = scorer.score_humor(caption, reference)
    return scores['humor_score']


if __name__ == "__main__":
    # Test the humor scorer
    scorer = HumorScorer()
    
    test_cases = [
        "When you realize it's Monday tomorrow",
        "Nobody:\nAbsolutely nobody:\nMe: *eating at 3am*",
        "POV: You're trying to study but your brain won't cooperate",
        "The dog when you open a bag of chips",
        "This is a descriptive sentence about an image.",
    ]
    
    print("Testing Humor Scorer:")
    print("=" * 60)
    
    for caption in test_cases:
        scores = scorer.score_humor(caption)
        print(f"\nCaption: {caption}")
        print(f"Humor Score: {scores['humor_score']:.3f}")
        print(f"  Format: {scores['format_score']:.2f} | "
              f"Sentiment: {scores['sentiment_score']:.2f} | "
              f"Surprise: {scores['surprise_score']:.2f}")
        print(f"  Length: {scores['length_score']:.2f} | "
              f"Punct: {scores['punctuation_score']:.2f} | "
              f"Informal: {scores['informality_score']:.2f}")
