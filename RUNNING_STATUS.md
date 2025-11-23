# 🚀 Project Running Status

## ✅ Services Currently Running

### 1. **FastAPI Backend** ✅ RUNNING
- **URL**: http://127.0.0.1:8000
- **Status**: Active and responding
- **Health Check**: http://127.0.0.1:8000/health
- **API Docs**: http://127.0.0.1:8000/docs (Swagger UI)
- **Alternative Docs**: http://127.0.0.1:8000/redoc

### 2. **Streamlit Frontend** ✅ RUNNING
- **URL**: http://localhost:8501
- **Status**: Active
- **Features**: Interactive UI for mental health predictions

---

## 📋 Test Results

### API Health Check
```json
{
  "status": "ok",
  "predictor_loaded": true
}
```

### Sample Prediction
**Input**: "I feel anxious and cannot sleep."

**Output**:
```json
{
  "prediction": "depression",
  "confidence": 0.3087,
  "probabilities": {
    "anxiety": 0.2304,
    "depression": 0.3087,
    "normal": 0.2304,
    "stress": 0.2304
  },
  "sentiment_score": {
    "neg": 0.333,
    "neu": 0.667,
    "pos": 0.0,
    "compound": -0.25
  },
  "emotion_keywords": [],
  "explanations": []
}
```

---

## 🔧 How to Access

### Option 1: Use the Web UI (Recommended)
1. Open your browser
2. Navigate to: **http://localhost:8501**
3. Enter text in the text area
4. Click "Predict Mental Health State"
5. View results with visualizations

### Option 2: Use the API Directly

#### Using cURL:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"I feel anxious and cannot sleep.\"}"
```

#### Using Python:
```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"text": "I feel anxious and cannot sleep."}
)
print(response.json())
```

#### Using the Test Script:
```bash
python test_api.py
```

### Option 3: API Documentation
- Visit: http://127.0.0.1:8000/docs
- Interactive Swagger UI allows testing directly from the browser

---

## 🛠️ Restart Services

### To Stop Services
1. Find the processes using ports 8000 and 8501:
   ```powershell
   netstat -ano | findstr ":8000 :8501"
   ```
2. Kill the processes (replace PID with actual process ID):
   ```powershell
   taskkill /PID <PID> /F
   ```

### To Start Services Again

**Windows PowerShell:**
```powershell
# Terminal 1 - Backend
cd C:\Users\HP\Desktop\AYUSH\mental_health_prediction
.\start_backend.ps1

# Terminal 2 - Frontend
cd C:\Users\HP\Desktop\AYUSH\mental_health_prediction
.\start_frontend.ps1
```

**Windows CMD (Alternative):**
```cmd
# Terminal 1 - Backend
cd C:\Users\HP\Desktop\AYUSH\mental_health_prediction
start_backend.bat

# Terminal 2 - Frontend
cd C:\Users\HP\Desktop\AYUSH\mental_health_prediction
start_frontend.bat
```

**Manual Start:**
```bash
# Terminal 1 - Backend
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 - Frontend
set MENTAL_HEALTH_API_URL=http://127.0.0.1:8000
streamlit run app/app.py --server.port 8501
```

---

## 📊 Project Features

✅ **NLP Text Preprocessing**
   - Lowercase conversion
   - URL and symbol removal
   - Stopword removal
   - Lemmatization
   - Tokenization

✅ **Multiple ML Models**
   - Logistic Regression (Best performing)
   - SVM
   - Random Forest
   - BERT Embeddings support

✅ **Sentiment Analysis**
   - VADER sentiment scoring
   - Emotion keyword extraction

✅ **Explainable AI (XAI)**
   - SHAP values for feature importance
   - Word importance visualization

✅ **Production-Ready API**
   - FastAPI with automatic documentation
   - CORS enabled
   - Error handling

✅ **Interactive Frontend**
   - Streamlit UI
   - Real-time predictions
   - Visualization charts
   - Confidence scores

---

## 🎯 Quick Test Commands

```powershell
# Test backend health
python -c "import requests; print(requests.get('http://127.0.0.1:8000/health').json())"

# Test prediction
python test_api.py

# Check running services
netstat -ano | findstr ":8000 :8501"
```

---

## 📝 Notes

- The backend must be running before starting the frontend
- If you see connection errors, ensure both services are running
- The model uses pre-trained artifacts from the `models/` directory
- All predictions are made in real-time based on the input text

---

**Last Updated**: Services are currently running and tested successfully! 🎉

