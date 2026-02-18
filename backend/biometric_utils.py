# biometric_utils.py - Advanced biometric processing utilities
import cv2
import numpy as np
import librosa
from scipy.spatial.distance import cosine
from sklearn.preprocessing import normalize
import logging
import base64
import io

logger = logging.getLogger(__name__)

class AdvancedFaceProcessor:
    """Advanced face processing with liveness detection"""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
    def detect_liveness(self, image):
        """Simple liveness detection based on eye and face features"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) == 0:
                return False, "No face detected"
            
            # Get the largest face
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y+h, x:x+w]
            
            # Detect eyes within face region
            eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 3)
            
            # Basic liveness checks
            if len(eyes) < 2:
                return False, "Eyes not clearly visible"
            
            # Check face size (too small might indicate photo)
            if w < 100 or h < 100:
                return False, "Face too small or distant"
            
            # Check brightness variation (photos tend to be more uniform)
            brightness_std = np.std(face_roi)
            if brightness_std < 20:
                return False, "Image appears too uniform (possible photo)"
            
            return True, "Liveness check passed"
            
        except Exception as e:
            logger.error(f"Liveness detection error: {str(e)}")
            return False, "Liveness detection failed"
    
    def extract_advanced_features(self, image_data):
        """Extract advanced facial features using multiple techniques"""
        try:
            # Convert to OpenCV format
            if isinstance(image_data, bytes):
                nparr = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                image = image_data
            
            if image is None:
                return None, "Invalid image data"
            
            # Liveness detection
            is_live, liveness_msg = self.detect_liveness(image)
            if not is_live:
                return None, liveness_msg
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return None, "No face detected"
            
            # Get the largest face
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            face_region = gray[y:y+h, x:x+w]
            
            # Multiple feature extraction methods
            features = {}
            
            # 1. Basic pixel features (resized face)
            face_resized = cv2.resize(face_region, (100, 100))
            features['pixel_features'] = face_resized.flatten()
            
            # 2. Histogram of Oriented Gradients (HOG)
            grad_x = cv2.Sobel(face_region, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_region, cv2.CV_64F, 0, 1, ksize=3)
            
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
            
            hist, _ = np.histogram(
                angle.flatten(), bins=36, range=(-180, 180),
                weights=magnitude.flatten()
            )
            features['hog_features'] = hist
            
            # 3. Local Binary Pattern (LBP) features
            lbp_features = self.compute_lbp(face_region)
            features['lbp_features'] = lbp_features
            
            # 4. Geometric features
            geometric_features = self.extract_geometric_features(face_region, faces[0])
            features['geometric_features'] = geometric_features
            
            # ----- Safe normalization helpers -----
            def safe_norm_vector(vec):
                vec = np.asarray(vec, dtype=np.float32)
                max_val = np.max(np.abs(vec))
                if max_val > 0:
                    return vec / max_val
                return vec

            # Combine all features
            combined_features = np.concatenate([
                features['pixel_features'] / 255.0,              # Normalize pixels 0–1
                safe_norm_vector(features['hog_features']),
                safe_norm_vector(features['lbp_features']),
                features['geometric_features']
            ])
            
            return combined_features, "Features extracted successfully"
            
        except Exception as e:
            logger.error(f"Advanced face processing error: {str(e)}")
            return None, f"Processing error: {str(e)}"
    
    def compute_lbp(self, image):
        """Compute Local Binary Pattern features"""
        try:
            rows, cols = image.shape
            lbp_image = np.zeros_like(image)
            
            for i in range(1, rows-1):
                for j in range(1, cols-1):
                    center = image[i, j]
                    pattern = 0
                    
                    # Compare with 8 neighbors
                    neighbors = [
                        image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                        image[i, j+1], image[i+1, j+1], image[i+1, j],
                        image[i+1, j-1], image[i, j-1]
                    ]
                    
                    for k, neighbor in enumerate(neighbors):
                        if neighbor >= center:
                            pattern |= (1 << k)
                    
                    lbp_image[i, j] = pattern
            
            # Create histogram of LBP patterns
            hist, _ = np.histogram(lbp_image.flatten(), bins=256, range=(0, 256))
            return hist
            
        except Exception as e:
            logger.error(f"LBP computation error: {str(e)}")
            return np.zeros(256)
    
    def extract_geometric_features(self, face_region, face_coords):
        """Extract geometric features from face"""
        try:
            x, y, w, h = face_coords
            
            # Basic geometric measurements
            aspect_ratio = w / h if h != 0 else 0
            face_area = w * h
            
            # Eye detection within face
            eyes = self.eye_cascade.detectMultiScale(face_region, 1.1, 3)
            eye_count = len(eyes)
            
            # Calculate eye distance if two eyes detected
            eye_distance = 0.0
            if len(eyes) >= 2:
                eye1, eye2 = eyes[0], eyes[1]
                eye_distance = np.sqrt((eye1[0] - eye2[0])**2 + (eye1[1] - eye2[1])**2)
            
            # Smile detection
            smiles = self.smile_cascade.detectMultiScale(face_region, 1.8, 20)
            smile_detected = len(smiles) > 0
            
            return np.array([
                float(aspect_ratio),
                float(face_area) / 10000.0,  # Normalize
                float(eye_count),
                float(eye_distance) / 100.0, # Normalize
                float(smile_detected)
            ], dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Geometric feature extraction error: {str(e)}")
            return np.zeros(5, dtype=np.float32)

class AdvancedVoiceProcessor:
    """Advanced voice processing with speaker verification"""
    
    def __init__(self):
        self.sample_rate = 22050
        self.n_mfcc = 13
        self.n_mels = 40
        
    def extract_advanced_features(self, audio_data):
        """Extract comprehensive voice features"""
        try:
            # ---------- Handle audio input formats ----------
            # 1) If it's a string, assume base64 or data URL
            if isinstance(audio_data, str):
                # If it's a data URL, split header and data
                if audio_data.startswith('data:audio'):
                    try:
                        header, b64data = audio_data.split(',', 1)
                    except ValueError:
                        b64data = audio_data
                else:
                    # Could be plain base64 string
                    b64data = audio_data

                audio_bytes = base64.b64decode(b64data)
                audio_buffer = io.BytesIO(audio_bytes)
                y, sr = librosa.load(audio_buffer, sr=self.sample_rate)

            # 2) Raw bytes
            elif isinstance(audio_data, bytes):
                audio_buffer = io.BytesIO(audio_data)
                y, sr = librosa.load(audio_buffer, sr=self.sample_rate)

            # 3) Fallback: assume file path
            else:
                y, sr = librosa.load(audio_data, sr=self.sample_rate)
            
            if len(y) == 0:
                return None, "Empty audio data"
            
            # Voice activity detection (simple energy-based)
            if not self.detect_voice_activity(y):
                return None, "No voice activity detected"
            
            features = {}
            
            # 1. MFCC features
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            features['mfcc'] = np.mean(mfccs, axis=1)
            features['mfcc_std'] = np.std(mfccs, axis=1)
            
            # 2. Mel-spectrogram features
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels)
            mel_mean = np.mean(mel_spec, axis=1)
            
            # 3. Chroma features (pitch-related)
            chroma = librosa.feature.chroma(y=y, sr=sr)
            features['chroma'] = np.mean(chroma, axis=1)
            
            # 4. Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            
            spectral_vec = np.array([
                np.mean(spectral_centroids),
                np.mean(spectral_rolloff),
                np.mean(spectral_bandwidth)
            ])
            
            # 5. Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)
            features['zcr'] = np.mean(zcr)
            
            # 6. Fundamental frequency (F0) estimation
            f0 = self.estimate_f0(y, sr)
            features['f0'] = f0
            
            # 7. Voice quality features
            voice_quality = self.extract_voice_quality(y, sr)
            features['voice_quality'] = voice_quality

            # ---------- Safe normalization ----------
            def safe_norm_vector(vec):
                vec = np.asarray(vec, dtype=np.float32)
                max_val = np.max(np.abs(vec))
                if max_val > 0:
                    return vec / max_val
                return vec

            mel_norm = safe_norm_vector(mel_mean)
            spectral_norm = safe_norm_vector(spectral_vec)

            combined_features = np.concatenate([
                features['mfcc'],
                features['mfcc_std'],
                mel_norm,
                features['chroma'],
                spectral_norm,
                [features['zcr']],
                features['f0'],
                features['voice_quality']
            ]).astype(np.float32)
            
            logger.info(f"Voice features extracted, length={combined_features.shape[0]}")
            return combined_features, "Voice features extracted successfully"
            
        except Exception as e:
            logger.error(f"Advanced voice processing error: {str(e)}")
            return None, f"Processing error: {str(e)}"
    
    def detect_voice_activity(self, audio_signal, threshold=0.001):
        """Simple voice activity detection based on energy"""
        try:
            energy = np.mean(audio_signal ** 2)
            logger.debug(f"VAD energy={energy:.6f}, threshold={threshold}")
            return energy > threshold
        except Exception:
            return False
    
    def estimate_f0(self, y, sr):
        """Estimate fundamental frequency"""
        try:
            autocorr = np.correlate(y, y, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            
            peaks = []
            for i in range(1, len(autocorr)-1):
                if autocorr[i] > autocorr[i-1] and autocorr[i] > autocorr[i+1]:
                    peaks.append((i, autocorr[i]))
            
            if not peaks:
                return np.array([0.0, 0.0, 0.0], dtype=np.float32)
            
            peaks.sort(key=lambda x: x[1], reverse=True)
            
            f0_period = peaks[0][0]
            f0_freq = sr / f0_period if f0_period > 0 else 0.0
            f0_strength = peaks[0][1]
            
            max_autocorr = np.max(autocorr) if np.max(autocorr) > 0 else 1.0
            
            return np.array([
                float(f0_freq) / 1000.0,           # Normalize to kHz
                float(f0_strength) / max_autocorr, # Normalize strength
                float(len(peaks))                  # Number of harmonics (rough)
            ], dtype=np.float32)
            
        except Exception as e:
            logger.error(f"F0 estimation error: {str(e)}")
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    
    def extract_voice_quality(self, y, sr):
        """Extract voice quality features"""
        try:
            if len(y) > sr:  # At least 1 second of audio
                frame_length = int(0.025 * sr)  # 25ms frames
                hop_length = int(0.01 * sr)     # 10ms hop
                
                frames = librosa.util.frame(
                    y, frame_length=frame_length,
                    hop_length=hop_length, axis=0
                )
                
                frame_energies = np.mean(frames ** 2, axis=1)
                jitter = float(np.std(frame_energies) / (np.mean(frame_energies) + 1e-8))
                
                shimmer = float(np.std(np.abs(y)) / (np.mean(np.abs(y)) + 1e-8))
                
                fft = np.fft.fft(y)
                magnitude = np.abs(fft)
                harmonics = np.sum(magnitude[:len(magnitude)//4])
                noise = np.sum(magnitude[len(magnitude)//4:])
                hnr = harmonics / (noise + 1e-8)
                
                return np.array(
                    [jitter, shimmer, np.log(hnr + 1.0)],
                    dtype=np.float32
                )
            
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Voice quality extraction error: {str(e)}")
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

class BiometricMatcher:
    """Advanced biometric matching algorithms"""
    
    @staticmethod
    def cosine_similarity(features1, features2):
        """Calculate cosine similarity between feature vectors"""
        try:
            f1 = np.asarray(features1, dtype=np.float32)
            f2 = np.asarray(features2, dtype=np.float32)

            norm1 = np.linalg.norm(f1)
            norm2 = np.linalg.norm(f2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            normalized1 = f1 / norm1
            normalized2 = f2 / norm2
            
            similarity = float(np.dot(normalized1, normalized2))
            return similarity
            
        except Exception as e:
            logger.error(f"Cosine similarity error: {str(e)}")
            return 0.0
    
    @staticmethod
    def euclidean_distance(features1, features2):
        """Calculate normalized Euclidean similarity"""
        try:
            f1 = np.asarray(features1, dtype=np.float32)
            f2 = np.asarray(features2, dtype=np.float32)

            distance = np.linalg.norm(f1 - f2)
            max_distance = np.sqrt(len(f1)) if len(f1) > 0 else 1.0
            normalized_distance = distance / max_distance
            similarity = 1.0 - normalized_distance  # Convert to similarity
            return float(max(0.0, similarity))
            
        except Exception as e:
            logger.error(f"Euclidean distance error: {str(e)}")
            return 0.0
    
    @staticmethod
    def weighted_similarity(similarities, weights=None):
        """Calculate weighted similarity score"""
        try:
            sims = np.asarray(similarities, dtype=np.float32)
            if weights is None:
                weights = np.ones_like(sims) / len(sims)
            else:
                weights = np.asarray(weights, dtype=np.float32)
            
            weighted_score = float(np.average(sims, weights=weights))
            return weighted_score
            
        except Exception as e:
            logger.error(f"Weighted similarity error: {str(e)}")
            return 0.0

# Utility functions for production use
def validate_biometric_quality(biometric_data, data_type):
    """Validate the quality of biometric data"""
    try:
        if data_type == 'face':
            processor = AdvancedFaceProcessor()
            features, message = processor.extract_advanced_features(biometric_data)
            return features is not None, message
            
        elif data_type == 'voice':
            processor = AdvancedVoiceProcessor()
            features, message = processor.extract_advanced_features(biometric_data)
            return features is not None, message
            
        return False, "Unknown biometric type"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"

def compare_biometrics(stored_features, current_features, biometric_type, threshold=None):
    """Compare biometric features with multiple algorithms"""
    try:
        if stored_features is None or current_features is None:
            return False, 0.0, "Missing feature data"
        
        stored_features = np.asarray(stored_features, dtype=np.float32)
        current_features = np.asarray(current_features, dtype=np.float32)

        if stored_features.shape != current_features.shape:
            return False, 0.0, "Feature length mismatch"
        
        # Set default thresholds
        if threshold is None:
            # Relaxed a bit for voice
            threshold = 0.7 if biometric_type == 'face' else 0.7
        
        # Calculate multiple similarity scores
        cosine_sim = BiometricMatcher.cosine_similarity(stored_features, current_features)
        euclidean_sim = BiometricMatcher.euclidean_distance(stored_features, current_features)
        
        # Weighted combination (cosine similarity weighted more heavily)
        weights = [0.7, 0.3]
        combined_score = BiometricMatcher.weighted_similarity(
            [cosine_sim, euclidean_sim], weights
        )
        
        is_match = combined_score >= threshold
        
        logger.info(
            f"{biometric_type.capitalize()} match={is_match}, "
            f"score={combined_score:.3f}, cos={cosine_sim:.3f}, euc={euclidean_sim:.3f}"
        )
        
        return is_match, combined_score, f"Match: {is_match}, Score: {combined_score:.3f}"
        
    except Exception as e:
        logger.error(f"Biometric comparison error: {str(e)}")
        return False, 0.0, f"Comparison error: {str(e)}"
