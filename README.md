# Music Genre Classification

## Project Overview
This project focuses on music genre classification using deep learning techniques. It extracts key musical features from audio files to train neural network models that can accurately predict the genre of music tracks.

## Tech Stack
- Python 3.10+
- TensorFlow / Keras
- NumPy, Pandas, Librosa
- Scikit-learn
- Matplotlib / Seaborn
- Dataset: GTZAN Music Genre Dataset

## Features Extracted
- **MFCC (Mel-frequency cepstrum):** Standard for audio classification, used for tone  
- **Chroma features:** Capture musical notes and chords; genres differ by chord progressions and scales  
- **Spectral contrast:** Differentiation of peaks vs. valleys; distinguishes frequency, distortion, energy, and noise  
- **Tonnetz:** Represents harmonic relationships between notes  
- **ZCR (Zero-crossing rate):** Frequency at which audio alternates between positive and negative amplitude  
- **Spectral centroid:** Brightness of sound — emphasizes vocals vs. bass  
- **Spectral rolloff:** Frequency where most of the signal energy is concentrated  
- **Spectral bandwidth:** Width of the frequency distribution  
- **RMS energy:** Average signal power over time  
- **Tempo:** Beats per minute (BPM)

## Data Augmentation
**Purpose:**  
To overcome dataset size limitations (only 100 samples per genre, 1,000 total), augmented versions of each file were created, expanding the dataset to 5,000 samples.

**Methods Used:**
- Time stretching: Speed up or slow down audio without altering pitch  
- Pitch shifting: Change pitch without affecting tempo  

## Results
- Achieved 94.13% test accuracy across 10 genres  
- Clear separability observed in confusion matrix visualization
