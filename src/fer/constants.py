"""Label spaces and the mapping between FER2025 and the HSEmotion head."""

# FER2025: .cls values 0-6, alphabetical class order.
FER_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# HSEmotion enet_b0_8_va_mtl: classifier = Linear(1280, 10)
#   logits[:, 0:8] -> these 8 emotions, logits[:, 8] valence, logits[:, 9] arousal
HSE_CLASSES = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
HSE_VALENCE_IDX, HSE_AROUSAL_IDX = 8, 9

# FER2025 label -> HSE logit index (Contempt, index 1, has no FER2025 counterpart).
FER_TO_HSE = [0, 2, 3, 4, 5, 6, 7]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
