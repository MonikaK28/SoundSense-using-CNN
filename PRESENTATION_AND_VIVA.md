# SoundSense AI - Presentation Notes and Viva Q&A

All numbers below are from the included run (`results/metrics.json`). If you retrain, update them.

## Suggested presentation (10 slides, about 8 minutes)

1. **Title and problem:** recognizing everyday sounds automatically (smart homes, accessibility, monitoring).
2. **Dataset:** ESC-10 from ESC-50, 10 classes x 40 clips, 5 s each, official folds (`results/class_distribution.png`).
3. **Sound as an image:** waveform to log-Mel spectrogram (`results/sample_spectrograms.png`).
4. **Preprocessing pipeline:** the 6 steps and why each exists; one shared file used for training and the app.
5. **Split and leakage control:** folds 1-3 / 4 / 5, train-only normalization and augmentation.
6. **CNN architecture:** diagram from `results/model_summary.txt`; 107k parameters.
7. **Training:** `accuracy.png`, `loss.png`; early stopping at best epoch 37 of 49.
8. **Evaluation:** test accuracy 82.5%, `confusion_matrix.png`, per-class table; baseline SVM 80.0%.
9. **Extras:** Grad-CAM, noise robustness curve, live mic, unknown-sound threshold, live demo.
10. **Limitations and future work:** small data, single split, closed set, noise; ideas: 5-fold CV, more data, noise-augmented training, open-set detection.

**Demo order:** Classify a test clip, then a mic recording, then Explainability, then Model Performance.

## Viva questions and answers

**1. Why convert audio to a spectrogram?**
A CNN is designed for grid-like data. A spectrogram shows how energy at each frequency changes over time, so sound patterns become visual patterns that convolution filters can detect.

**2. Why the Mel scale and decibels?**
The Mel scale spaces frequencies roughly the way human hearing does (finer resolution at low pitch). Sound power spans a huge range, so converting to decibels (log scale) compresses it and keeps quiet and loud details visible.

**3. Why 22,050 Hz and exactly 5 seconds?**
22,050 Hz covers frequencies up to about 11 kHz, enough for these classes, at half the data of 44.1 kHz. A CNN needs a fixed input size, and ESC-50 clips are 5 s; shorter uploads are zero-padded and longer ones are trimmed (or windowed).

**4. What is data leakage and how did you avoid it?**
Leakage is when information from the test data influences training. I used the official ESC folds, which keep clips cut from the same source recording together; a notebook assertion checks no source recording appears in two splits. Normalization statistics are computed on training clips only, augmentation is applied to training clips only, and the test fold is evaluated once at the end.

**5. Why did you use a validation set as well as a test set?**
The validation fold drives early stopping and learning-rate reduction and picks the best checkpoint. If I had used the test fold for that, the test score would be optimistically biased.

**6. Explain your architecture.**
Three blocks of Conv(3x3) - BatchNorm - ReLU - MaxPool - Dropout with 16, 32, 64 filters, then a fourth conv block with 128 filters, global average pooling, dropout, a Dense(64) layer, and a 10-neuron softmax. Convolutions learn local time-frequency patterns, pooling adds tolerance to small shifts and reduces size, batch norm stabilizes training, dropout reduces overfitting, and softmax gives class probabilities.

**7. Why global average pooling instead of Flatten?**
It has far fewer parameters (less overfitting on 240 clips), and it keeps a clear link between the last conv feature maps and the class score, which Grad-CAM uses.

**8. Why categorical cross-entropy and Adam?**
Cross-entropy is the standard loss for multi-class classification with softmax outputs; it penalizes confident wrong predictions. Adam adapts the learning rate per parameter and works well with little tuning.

**9. Your dataset is tiny. How did you handle that?**
A small model, augmentation (time shift, noise, time/frequency masking), dropout, batch norm, early stopping and learning-rate reduction. These reduce overfitting but do not remove it: training accuracy (89.6%) is above validation (85.0%) and test (82.5%).

**10. Is 82.5% good?**
It is reasonable for 240 training clips and a from-scratch model, but the test set has 80 clips, so one clip is 1.25 points and the estimate carries real uncertainty. I did not run 5-fold cross-validation, so I cannot claim a mean over folds.

**11. Did the CNN beat a classical method?**
Only marginally. An SVM on MFCC statistics scored 80.0% versus 82.5% for the CNN, a difference of two clips. I report this honestly; the CNN did hold up better under moderate noise (78.8% vs 57.5% at 20 dB).

**12. What do precision, recall and F1 mean?**
Precision: of the clips predicted as a class, how many were correct. Recall: of the clips truly in a class, how many were found. F1: their harmonic mean. Example: Sneezing has precision 1.00 but recall 0.50, meaning that when the model says sneezing it is right, but it misses half of the sneezes.

**13. Which classes are confused and why?**
See `confusion_matrix.png` and `misclassified.png`. Dog (F1 0.625) is weakest; short transient sounds like barks, sneezes and clock ticks have similar brief broadband bursts, while rain and sea waves are both noise-like. (Check the actual confusion pairs in your matrix before stating specific ones.)

**14. How do you know the model is not overfitting badly?**
Validation loss stops improving while training accuracy keeps rising; early stopping restores the epoch with lowest validation loss (epoch 37). The validation and test accuracies are close (85.0% and 82.5%), but the gap to training accuracy shows some overfitting remains.

**15. What is Grad-CAM?**
It takes the gradient of a class score with respect to the last conv layer's feature maps, averages it into one weight per map, and sums the weighted maps into a heatmap over the spectrogram. It shows which time-frequency regions supported a decision. It is approximate and low-resolution, so it is an aid, not proof.

**16. What happens with a sound that is not one of the 10 classes?**
Softmax must output probabilities that sum to 1, so it always favours some class. The app flags predictions below a confidence threshold (default 60%) as "Unknown sound", which catches silence and many ambiguous clips. It is not reliable: a pure sine tone was labelled "Rooster" at 97% and white noise "Rain" at 96%. Proper open-set detection is future work.

**17. How do you make sure training and the app use the same preprocessing?**
Both import the same `audio_processing.py` and load the same `norm_stats.npz`. I verified it: running `predict.py` on the raw test audio files gives 66/80 = 82.5%, identical to the notebook.

**18. What would you improve with more time?**
5-fold cross-validation, more or different data (all 50 classes or a larger dataset), noise-augmented training for robustness, open-set rejection, and comparing with transfer learning (as a clearly labelled separate experiment).

**19. Why does accuracy collapse at 10 dB noise?**
Training augmentation only used noise at 15-40 dB SNR, and white noise masks the spectral structure the CNN relies on. Training with lower-SNR noise should help; I have not tested that.

**20. Why Streamlit and what does it do here?**
It turns the Python inference code into an interactive web app quickly: upload or record audio, run the same preprocessing and model, and display plots. The app loads the real saved model and shows an informative message if files are missing.
