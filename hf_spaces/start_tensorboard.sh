#!/bin/bash
# TensorBoard startup script for HuggingFace Spaces
# Run this in Space terminal to enable TensorBoard monitoring

echo "🔧 Starting TensorBoard on port 6006..."
echo "📊 Monitoring logs at: outputs/logs"

# Create logs directory if it doesn't exist
mkdir -p outputs/logs

# Start TensorBoard in background
tensorboard --logdir outputs/logs \
    --host 0.0.0.0 \
    --port 6006 \
    --reload_interval 10 \
    --samples_per_plugin="images=100,text=100" \
    &

TENSORBOARD_PID=$!

echo "✅ TensorBoard started with PID: $TENSORBOARD_PID"
echo "🌐 Access at: http://your-space-url:6006"
echo ""
echo "ℹ️  Note: You may need to enable port 6006 in Space settings"
echo "ℹ️  Go to: Space Settings → Ports → Add Port 6006"
echo ""
echo "🛑 To stop TensorBoard: kill $TENSORBOARD_PID"

# Keep script running
wait $TENSORBOARD_PID
