# JutsuVision - Naruto Hand Sign Recognition System

## Overview
Real-time hand gesture recognition system that detects Naruto-style jutsu hand signs and sends them to Unity via WebSocket for particle effect visualization.

## Requirements

### Python Environment
```
Python 3.8+
opencv-python-headless
mediapipe
scikit-learn
numpy
websocket-client
```

### Unity
- Unity 2021.3+
- WebSocketSharp package

## Installation

1. Create virtual environment:
```bash
python3 -m venv jutsu_venv
source jutsu_venv/bin/activate
pip install -r requirements.txt
```

2. Run training (optional - use synthetic data):
```bash
python 02_train_model.py --synthetic
```

## Usage

### Step 1: Data Collection (Optional)
```bash
python 01_collect_data.py
```
- Press 0-7 to select hand sign
- Press SPACE to start/stop recording
- Press Q to quit

### Step 2: Train Model
```bash
# With synthetic data
python 02_train_model.py --synthetic

# With your data
python 02_train_model.py
```

### Step 3: Run Inference
```bash
python 03_inference.py
```

## Hand Signs

| Sign | Description |
|------|-------------|
| Tiger | Index & middle up, thumb holding ring & pinky |
| Snake | Index & middle together, thumb on middle |
| Ram | All fingers interlocked |
| Dragon | Index, middle, thumb touch tips |
| Ox | Fist with index & thumb touching |
| Horse | All fingers spread wide |
| Monkey | Fingers curled like monkey paws |

## Jutsu Combos

### Basic Jutsu
| Combo | Sequence | Chakra Cost |
|-------|----------|-------------|
| Fireball Jutsu | Snake → Ram → Tiger | 30 |
| Lightning Jutsu | Bird → Tiger | 25 |
| Water Dragon | Dragon → Horse → Tiger | 35 |
| Shadow Clone | Monkey → Ox → Ram → Tiger | 50 |

### Fusion Jutsu
| Combo | Requirements | Chakra Cost |
|-------|-------------|-------------|
| Fire Tornado | Fireball + Wind Jutsu | 60 |
| Storm Dragon | Lightning + Water Dragon | 70 |

## Unity Integration

1. Import WebSocketSharp to Unity:
   - Download WebSocketSharp DLL
   - Place in Assets/Plugins

2. Add JutsuReceiver.cs to a GameObject

3. Assign particle systems or leave empty for defaults

4. Set WebSocket URL (default: ws://localhost:8080)

5. Build and run

## Controls

### Data Collection
- `0-7`: Select hand sign
- `SPACE`: Toggle recording
- `Q`: Quit

### Inference
- `Q`: Quit

## Files

```
JutsuVision/
├── 01_collect_data.py    # Data collection script
├── 02_train_model.py     # Model training script  
├── 03_inference.py       # Real-time inference
├── models/               # Trained models
├── jutsu_data/          # Training data
├── Unity/
│   └── JutsuReceiver.cs # Unity C# script
├── tests/
│   └── test_jutsu.py    # Test cases
└── README.md
```

## Performance

- Minimum 20 FPS
- Model accuracy: 90%+
- WebSocket latency: <50ms
