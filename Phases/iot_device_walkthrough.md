# 🌾 IoT Field Device — Complete Build Walkthrough
### Measure Real Metadata for SugarcaneAI

---

## 🎯 What This Device Does

You carry this device into the sugarcane field. It automatically measures:
- 🌡️ **Temperature** (°C)
- 💧 **Humidity** (%)
- 🌱 **Soil Moisture** (%)
- 📡 **GPS location** → fetch real **Rainfall** from Open-Meteo API
- 📷 **Captures the leaf photo** (or accepts a photo from your phone)

Then it sends everything to your SugarcaneAI model and shows the disease prediction on a small screen — or sends it to your phone via WiFi.

---

## 🧰 Components List (Bill of Materials)

| # | Component | Purpose | Indian Price (approx) |
|---|-----------|---------|----------------------|
| 1 | **Raspberry Pi 4B (2GB)** | Main computer — runs the AI model | ₹4,500–6,000 |
| 2 | **DHT22 sensor** (AM2302) | Measures Temperature + Humidity | ₹150–200 |
| 3 | **Capacitive Soil Moisture Sensor v1.2** | Measures soil water content | ₹100–150 |
| 4 | **MCP3008** (8-channel ADC chip) | Converts analog soil sensor → digital | ₹60–80 |
| 5 | **NEO-6M GPS Module** | Location → rainfall from API | ₹300–500 |
| 6 | **Raspberry Pi Camera Module v2** | 8MP camera for leaf photos | ₹800–1,200 |
| 7 | **3.5" TFT Touchscreen** (optional) | Show results in the field | ₹600–1,000 |
| 8 | **Jumper wires** (male-female, female-female) | Connections | ₹100 |
| 9 | **Breadboard** (half-size) | Prototyping | ₹80–120 |
| 10 | **Power bank 20,000mAh** | Power in the field | ₹1,000–1,500 |
| 11 | **Weatherproof box** (optional) | Protect from rain | ₹200–400 |
| **TOTAL** | | | **~₹8,000–11,000** |

> 💡 **Alternative:** If Raspberry Pi 4B is too expensive, you can use **Raspberry Pi Zero 2W** (₹1,500) but the AI model won't run on it — you'll send data to Colab instead (see Section 7).

---

## 🔌 Wiring Diagram

### Raspberry Pi GPIO Pin Reference

```
Raspberry Pi 4B GPIO Layout (40-pin):
     3.3V  [1]  [2]  5V
      SDA1  [3]  [4]  5V
      SCL1  [5]  [6]  GND
  GPIO  4  [7]  [8]  GPIO 14 (TX)
       GND  [9] [10]  GPIO 15 (RX)
  GPIO 17 [11] [12]  GPIO 18
  GPIO 27 [13] [14]  GND
  GPIO 22 [15] [16]  GPIO 23
      3.3V [17] [18]  GPIO 24
  GPIO 10 [19] [20]  GND  (SPI MOSI)
   GPIO 9 [21] [22]  GPIO 25 (SPI MISO)
  GPIO 11 [23] [24]  GPIO 8  (SPI CE0)
       GND [25] [26]  GPIO 7  (SPI CE1)
       ... 
```

---

### Sensor 1: DHT22 (Temperature + Humidity)

**DHT22 has 3 pins:** VCC, DATA, GND

```
DHT22 Pin    →    Raspberry Pi Pin
─────────────────────────────────
VCC (3.3V)   →    Pin 1  (3.3V)
DATA         →    Pin 7  (GPIO 4)
GND          →    Pin 9  (GND)

⚠️ IMPORTANT: Put a 10kΩ pull-up resistor between DATA and VCC
              (connects DATA pin to 3.3V through the resistor)

                   3.3V
                    |
                  [10kΩ]
                    |
DHT22-DATA ─────────┤──── GPIO 4
                    
DHT22-VCC ───────── 3.3V
DHT22-GND ───────── GND
```

---

### Sensor 2: Capacitive Soil Moisture Sensor + MCP3008

Soil moisture sensors output an ANALOG signal (0–3.3V). Raspberry Pi can only read DIGITAL signals. So we need MCP3008 (ADC = Analog to Digital Converter).

**MCP3008 connections (SPI interface):**

```
MCP3008 Pin   →   Raspberry Pi Pin
───────────────────────────────────
VDD (Pin 16)  →   Pin 1  (3.3V)
VREF (Pin 15) →   Pin 1  (3.3V)
AGND (Pin 14) →   Pin 9  (GND)
CLK  (Pin 13) →   Pin 23 (GPIO 11, SPI CLK)
DOUT (Pin 12) →   Pin 21 (GPIO 9,  SPI MISO)
DIN  (Pin 11) →   Pin 19 (GPIO 10, SPI MOSI)
CS   (Pin 10) →   Pin 24 (GPIO 8,  SPI CE0)
DGND (Pin 9)  →   Pin 9  (GND)

Soil Sensor   →   MCP3008
──────────────────────────
AOUT          →   CH0 (Pin 1 of MCP3008)
VCC           →   3.3V
GND           →   GND
```

**MCP3008 schematic:**
```
        MCP3008
   ┌────────────────┐
   │ CH0 ─── AOUT (soil sensor)
   │ CH1 ─── (unused)
   │ ...
   │ CS  ─── GPIO 8 (CE0)
   │ CLK ─── GPIO 11
   │ DOUT─── GPIO 9
   │ DIN ─── GPIO 10
   │ VDD ─── 3.3V
   │ GND ─── GND
   └────────────────┘
```

---

### Sensor 3: NEO-6M GPS Module

GPS module communicates via UART (serial).

```
NEO-6M Pin   →   Raspberry Pi Pin
───────────────────────────────────
VCC          →   Pin 2  (5V)
GND          →   Pin 6  (GND)
TX           →   Pin 10 (GPIO 15, RX of Pi)
RX           →   Pin 8  (GPIO 14, TX of Pi)
```

> ⚠️ Enable UART in Raspberry Pi:
> `sudo raspi-config` → Interface Options → Serial Port → Enable

---

### Camera: Raspberry Pi Camera Module v2

```
Connect the camera ribbon cable to the CSI camera port
(the slot on the Pi labeled "CAMERA" with a latch)

Enable it:
sudo raspi-config → Interface Options → Camera → Enable
```

---

### Full Wiring Summary Diagram

```
                        RASPBERRY PI 4B
                    ┌───────────────────────┐
                    │                       │
3.3V ───────────────┤ Pin 1         Pin 2 ├──── 5V ──── GPS VCC
                    │                       │
SDA ────────────────┤ Pin 3         Pin 4 ├──── 5V
                    │                       │
SCL ────────────────┤ Pin 5         Pin 6 ├──── GND ─── DHT22 GND
                    │                       │                 MCP3008 GND
DHT22 DATA ─────────┤ Pin 7         Pin 8 ├──── GPS RX
                    │                       │
GND ────────────────┤ Pin 9        Pin 10 ├──── GPS TX
                    │                       │
                    │        Pin 19 ├──── MCP3008 DIN (MOSI)
                    │        Pin 21 ├──── MCP3008 DOUT (MISO)
                    │        Pin 23 ├──── MCP3008 CLK
                    │        Pin 24 ├──── MCP3008 CS
                    │                       │
                    │      [Camera CSI] ──── Raspberry Pi Camera
                    └───────────────────────┘
                    
DHT22: VCC→Pin1, DATA→Pin7 (via 10kΩ to Pin1), GND→Pin9
MCP3008: CH0←Soil Sensor AOUT, rest as above
GPS: VCC→Pin2, GND→GND, TX→Pin10, RX→Pin8
```

---

## 💻 Code — Step by Step

### Step 1: Enable SPI and Install Libraries

```bash
# On Raspberry Pi terminal:
sudo raspi-config
# → Interface Options → SPI → Enable
# → Interface Options → Camera → Enable
# → Interface Options → Serial Port → Enable (no login shell, yes hardware serial)

# Reboot
sudo reboot

# Install Python libraries
pip install RPi.GPIO
pip install adafruit-circuitpython-dht
pip install spidev
pip install pyserial
pip install pynmea2
pip install requests
pip install Pillow
pip install torch torchvision  # if running model locally
```

---

### Step 2: DHT22 Code (Temperature + Humidity)

```python
# sensors/dht22_reader.py
import adafruit_dht
import board
import time

class DHT22Reader:
    def __init__(self, gpio_pin=board.D4):
        """Initialize DHT22 on GPIO 4 (BCM pin 4 = board.D4)."""
        self.sensor = adafruit_dht.DHT22(gpio_pin)
    
    def read(self, retries=5):
        """Read temperature and humidity. Returns (temp_C, humidity_%)."""
        for attempt in range(retries):
            try:
                temperature = self.sensor.temperature  # Celsius
                humidity = self.sensor.humidity        # %
                if temperature is not None and humidity is not None:
                    return round(temperature, 1), round(humidity, 1)
            except RuntimeError as e:
                # DHT22 sometimes fails — just retry
                print(f"DHT22 read attempt {attempt+1} failed: {e}")
                time.sleep(2)
        
        raise RuntimeError("DHT22 failed after all retries")
    
    def cleanup(self):
        self.sensor.exit()


# Test:
if __name__ == "__main__":
    reader = DHT22Reader()
    temp, hum = reader.read()
    print(f"Temperature: {temp}°C")
    print(f"Humidity: {hum}%")
```

---

### Step 3: Soil Moisture Code (via MCP3008)

```python
# sensors/soil_moisture_reader.py
import spidev
import time

class SoilMoistureReader:
    """Read capacitive soil moisture sensor via MCP3008 ADC on SPI."""
    
    # Calibration values — YOU MUST CALIBRATE THESE:
    # 1. Put sensor in DRY AIR → record value → that's DRY_VALUE
    # 2. Put sensor in WATER   → record value → that's WET_VALUE
    DRY_VALUE = 870   # typical value in air (adjust after testing!)
    WET_VALUE = 400   # typical value in water (adjust after testing!)
    
    def __init__(self, channel=0, bus=0, device=0):
        """
        channel: MCP3008 channel (0-7), we use CH0
        bus=0, device=0: SPI bus 0, CE0
        """
        self.channel = channel
        self.spi = spidev.SpiDev()
        self.spi.open(bus, device)
        self.spi.max_speed_hz = 1_350_000  # 1.35 MHz
    
    def _read_raw(self):
        """Read raw 10-bit ADC value (0–1023)."""
        # MCP3008 protocol: send 3 bytes, read 3 bytes
        adc_response = self.spi.xfer2([
            0x01,                           # start bit
            (0x08 + self.channel) << 4,     # single-ended, channel select
            0x00                            # don't care
        ])
        # Extract 10-bit result from response bytes
        raw = ((adc_response[1] & 3) << 8) + adc_response[2]
        return raw
    
    def read_percent(self):
        """Return soil moisture as 0–100% (0=dry, 100=saturated)."""
        raw = self._read_raw()
        # Map: DRY_VALUE=0%, WET_VALUE=100%
        # Note: capacitive sensor reads LOWER when WET
        moisture_pct = (self.DRY_VALUE - raw) / (self.DRY_VALUE - self.WET_VALUE) * 100
        moisture_pct = max(0.0, min(100.0, moisture_pct))  # clamp to [0,100]
        return round(moisture_pct, 1)
    
    def calibrate(self):
        """Interactive calibration helper."""
        print("=== SOIL SENSOR CALIBRATION ===")
        input("1. Hold sensor in DRY AIR. Press Enter when ready...")
        dry_readings = [self._read_raw() for _ in range(10)]
        self.DRY_VALUE = sum(dry_readings) // len(dry_readings)
        print(f"   Dry value: {self.DRY_VALUE}")
        
        input("2. Put sensor tip in WATER. Press Enter when ready...")
        wet_readings = [self._read_raw() for _ in range(10)]
        self.WET_VALUE = sum(wet_readings) // len(wet_readings)
        print(f"   Wet value: {self.WET_VALUE}")
        
        print(f"Calibration done! DRY={self.DRY_VALUE}, WET={self.WET_VALUE}")
    
    def cleanup(self):
        self.spi.close()


# Test:
if __name__ == "__main__":
    reader = SoilMoistureReader(channel=0)
    # reader.calibrate()  # run this ONCE to calibrate
    pct = reader.read_percent()
    print(f"Soil Moisture: {pct}%")
    reader.cleanup()
```

> **HOW TO CALIBRATE:**
> 1. Run `python sensors/soil_moisture_reader.py` and call `.calibrate()`
> 2. First hold the sensor in open air → note the DRY_VALUE
> 3. Then dip sensor tip in a glass of water → note the WET_VALUE
> 4. Update those two constants in the code
> 5. Only needs to be done ONCE per sensor

---

### Step 4: GPS Code + Rainfall API

```python
# sensors/gps_rainfall_reader.py
import serial
import pynmea2
import requests
import time

class GPSRainfallReader:
    """Read GPS location and fetch real rainfall from Open-Meteo API."""
    
    def __init__(self, port="/dev/serial0", baudrate=9600, timeout=10):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
    
    def get_gps_location(self, max_wait_seconds=60):
        """Read GPS until we get a fix. Returns (latitude, longitude) or None."""
        print("Waiting for GPS fix...")
        start = time.time()
        
        try:
            with serial.Serial(self.port, self.baudrate, timeout=1) as ser:
                while time.time() - start < max_wait_seconds:
                    line = ser.readline().decode("ascii", errors="replace").strip()
                    
                    if line.startswith("$GPRMC") or line.startswith("$GNRMC"):
                        try:
                            msg = pynmea2.parse(line)
                            if msg.status == "A":  # A = Active (valid fix)
                                lat = float(msg.latitude)
                                lon = float(msg.longitude)
                                print(f"GPS fix: {lat:.5f}, {lon:.5f}")
                                return lat, lon
                        except pynmea2.ParseError:
                            continue
        except serial.SerialException as e:
            print(f"GPS serial error: {e}")
        
        print("GPS fix failed (timeout or no satellite signal)")
        return None
    
    def get_rainfall_from_api(self, latitude, longitude):
        """Fetch today's rainfall (mm) from Open-Meteo — FREE, no API key needed."""
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "daily": "precipitation_sum",
            "timezone": "Asia/Kolkata",
            "past_days": 1,
            "forecast_days": 1,
        }
        
        try:
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()
            # precipitation_sum is a list [yesterday, today]
            rainfall_today = data["daily"]["precipitation_sum"][-1]
            if rainfall_today is None:
                rainfall_today = 0.0
            print(f"Rainfall today: {rainfall_today} mm")
            return round(rainfall_today, 1)
        
        except Exception as e:
            print(f"API call failed: {e}. Defaulting to 0.0 mm")
            return 0.0
    
    def get_full_data(self):
        """Get GPS + rainfall. Returns (lat, lon, rainfall_mm)."""
        location = self.get_gps_location()
        if location:
            lat, lon = location
            rainfall = self.get_rainfall_from_api(lat, lon)
            return lat, lon, rainfall
        else:
            # Fallback: use a known location (e.g. your village)
            DEFAULT_LAT = 17.3850   # Change to your village latitude
            DEFAULT_LON = 76.8260   # Change to your village longitude
            print(f"Using default location: {DEFAULT_LAT}, {DEFAULT_LON}")
            rainfall = self.get_rainfall_from_api(DEFAULT_LAT, DEFAULT_LON)
            return DEFAULT_LAT, DEFAULT_LON, rainfall


# Test:
if __name__ == "__main__":
    reader = GPSRainfallReader()
    lat, lon, rain = reader.get_full_data()
    print(f"Location: {lat}, {lon}")
    print(f"Rainfall: {rain} mm")
```

---

### Step 5: Camera Code

```python
# sensors/camera_reader.py
from picamera2 import Picamera2
import time
from datetime import datetime

class FieldCamera:
    """Capture a leaf photo using Raspberry Pi Camera."""
    
    def __init__(self, save_dir="/home/pi/field_captures"):
        import os
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir
        self.camera = Picamera2()
        # Configure for still photo (high quality)
        config = self.camera.create_still_configuration(
            main={"size": (2592, 1944)},   # 5MP
            lores={"size": (640, 480)},
        )
        self.camera.configure(config)
    
    def capture(self, filename=None):
        """Capture image. Returns path to saved file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"leaf_{timestamp}.jpg"
        
        filepath = f"{self.save_dir}/{filename}"
        
        self.camera.start()
        time.sleep(2)  # let camera adjust exposure
        self.camera.capture_file(filepath)
        self.camera.stop()
        
        print(f"Photo saved: {filepath}")
        return filepath
    
    def close(self):
        self.camera.close()


# Test:
if __name__ == "__main__":
    cam = FieldCamera()
    path = cam.capture()
    print(f"Captured: {path}")
    cam.close()
```

---

### Step 6: Main Integration Script

```python
# field_scan.py — Run this in the field!
"""
SugarcaneAI Field Scanner
Run with: python field_scan.py
"""

import sys
import json
import time
import requests
from datetime import datetime
from pathlib import Path

# Import our sensors
from sensors.dht22_reader import DHT22Reader
from sensors.soil_moisture_reader import SoilMoistureReader
from sensors.gps_rainfall_reader import GPSRainfallReader
from sensors.camera_reader import FieldCamera

# ─────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────

# Option A: Run model LOCALLY on Raspberry Pi (slow but offline)
RUN_LOCAL = False

# Option B: Send to your Colab/server (fast, needs WiFi)
COLAB_API_URL = "http://your-ngrok-url.ngrok.io/predict"
# (we'll set this up in the next section)

SAVE_RESULTS_TO = "/home/pi/field_results"
Path(SAVE_RESULTS_TO).mkdir(exist_ok=True)


def collect_all_metadata():
    """Read all 4 metadata features from sensors."""
    
    print("\n" + "="*50)
    print("  SugarcaneAI Field Scanner — Collecting Data")
    print("="*50)
    
    # 1. Temperature + Humidity
    print("\n📡 Reading DHT22 (Temperature + Humidity)...")
    dht = DHT22Reader()
    temperature, humidity = dht.read()
    dht.cleanup()
    print(f"   ✅ Temperature: {temperature}°C")
    print(f"   ✅ Humidity: {humidity}%")
    
    # 2. Soil Moisture
    print("\n🌱 Reading Soil Moisture Sensor...")
    soil = SoilMoistureReader(channel=0)
    soil_moisture = soil.read_percent()
    soil.cleanup()
    print(f"   ✅ Soil Moisture: {soil_moisture}%")
    
    # 3. GPS + Rainfall
    print("\n📍 Getting GPS Location + Rainfall...")
    gps = GPSRainfallReader()
    lat, lon, rainfall = gps.get_full_data()
    print(f"   ✅ Location: {lat:.5f}, {lon:.5f}")
    print(f"   ✅ Rainfall: {rainfall} mm")
    
    return {
        "temperature": temperature,
        "humidity": humidity,
        "soil_moisture": soil_moisture,
        "rainfall": rainfall,
        "latitude": lat,
        "longitude": lon,
        "timestamp": datetime.now().isoformat()
    }


def capture_leaf_photo():
    """Capture leaf photo."""
    print("\n📷 Capturing leaf photo...")
    input("   Point camera at the sugarcane leaf. Press Enter to capture...")
    cam = FieldCamera()
    photo_path = cam.capture()
    cam.close()
    return photo_path


def send_to_model_api(photo_path, metadata):
    """Send photo + metadata to the model running on Colab/server."""
    print("\n🤖 Sending to SugarcaneAI model...")
    
    with open(photo_path, "rb") as img_file:
        response = requests.post(
            COLAB_API_URL,
            files={"image": img_file},
            data={
                "temperature": metadata["temperature"],
                "humidity": metadata["humidity"],
                "soil_moisture": metadata["soil_moisture"],
                "rainfall": metadata["rainfall"],
            },
            timeout=30
        )
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"API error: {response.status_code}")
        return None


def run_model_locally(photo_path, metadata):
    """Run the model directly on Raspberry Pi (slow ~8 seconds)."""
    import torch
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0, "/home/pi/MultiModal-Cane-Disease-Detection")
    from src.models.sugarcane_classifier import SugarcaneClassifier
    from src.evaluation.mc_dropout import mc_predict
    
    model = SugarcaneClassifier(num_classes=4)
    ckpt = torch.load("/home/pi/checkpoints/best_model.pt", map_location="cpu")
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    img = Image.open(photo_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)
    
    _META_RANGES = [(15, 45), (20, 100), (0, 100), (0, 300)]
    raw = [metadata["temperature"], metadata["humidity"],
           metadata["soil_moisture"], metadata["rainfall"]]
    norm = [(v - lo) / (hi - lo) for v, (lo, hi) in zip(raw, _META_RANGES)]
    meta_tensor = torch.tensor([norm], dtype=torch.float32)
    
    result = mc_predict(model, img_tensor, meta_tensor, device="cpu", num_passes=10)
    
    class_names = ["Healthy", "Grassy Shoot", "Smut", "Pokkah Boeng"]
    return {
        "disease": class_names[result["pred_class"]],
        "confidence": round(float(result["confidence"]) * 100, 1),
        "uncertainty": round(float(result["uncertainty"]) * 1000, 3),
        "all_probs": {class_names[i]: round(float(result["mean_probs"][i]) * 100, 1) for i in range(4)}
    }


def display_result(result, metadata):
    """Print the final diagnosis to terminal."""
    print("\n" + "="*55)
    print("  🌾 SUGARCANE AI DIAGNOSIS")
    print("="*55)
    
    disease = result.get("disease", "Unknown")
    confidence = result.get("confidence", 0)
    uncertainty = result.get("uncertainty", 0)
    
    color = "✅" if disease == "Healthy" else "⚠️"
    print(f"  {color} Disease: {disease}")
    print(f"  🎯 Confidence: {confidence}%")
    print(f"  📊 Uncertainty: {uncertainty}×10⁻³")
    print(f"\n  Environmental Conditions:")
    print(f"    Temperature:  {metadata['temperature']}°C")
    print(f"    Humidity:     {metadata['humidity']}%")
    print(f"    Soil:         {metadata['soil_moisture']}%")
    print(f"    Rainfall:     {metadata['rainfall']} mm")
    
    if "all_probs" in result:
        print(f"\n  Class Probabilities:")
        for cls, prob in result["all_probs"].items():
            bar = "█" * int(prob / 5)
            print(f"    {cls:<15} {bar:<20} {prob}%")
    
    if confidence < 60:
        print(f"\n  ⚠️  LOW CONFIDENCE — Consult agricultural expert")
    
    print("="*55)


def save_record(photo_path, metadata, result):
    """Save the complete record to JSON for later upload to training dataset."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    record = {
        "timestamp": timestamp,
        "photo_path": str(photo_path),
        "metadata": metadata,
        "prediction": result,
        "device": "RaspberryPi-FieldScanner-v1"
    }
    
    output_file = f"{SAVE_RESULTS_TO}/scan_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(record, f, indent=2)
    
    print(f"\n💾 Record saved: {output_file}")
    return output_file


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        # Collect sensor data
        metadata = collect_all_metadata()
        
        # Capture photo
        photo_path = capture_leaf_photo()
        
        # Run AI model
        if RUN_LOCAL:
            result = run_model_locally(photo_path, metadata)
        else:
            result = send_to_model_api(photo_path, metadata)
        
        if result:
            display_result(result, metadata)
            save_record(photo_path, metadata, result)
        else:
            print("❌ Model prediction failed")
    
    except KeyboardInterrupt:
        print("\n\nScanner stopped by user.")
```

---

### Step 7: Expose Your Colab Model as an API

Since Raspberry Pi Zero/4B might be slow for the full model, run the model on **Colab** and expose it as an API using **ngrok**.

**Add this to your Colab notebook as a new cell:**

```python
# CELL — Start SugarcaneAI as an API server
!pip install flask pyngrok pillow -q

from flask import Flask, request, jsonify
from pyngrok import ngrok
import torch, io
from PIL import Image
from torchvision import transforms

# Load model (use your existing loaded model)
# _crossattn is already loaded from Cell 10

app = Flask(__name__)

CLASS_NAMES = ["Healthy", "Grassy Shoot", "Smut", "Pokkah Boeng"]
_META_RANGES = [(15, 45), (20, 100), (0, 100), (0, 300)]

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.route("/predict", methods=["POST"])
def predict():
    # Get image
    img_file = request.files.get("image")
    if not img_file:
        return jsonify({"error": "No image provided"}), 400
    
    img = Image.open(io.BytesIO(img_file.read())).convert("RGB")
    img_tensor = IMG_TRANSFORM(img).unsqueeze(0)
    
    # Get metadata
    temperature   = float(request.form.get("temperature", 28))
    humidity      = float(request.form.get("humidity", 70))
    soil_moisture = float(request.form.get("soil_moisture", 50))
    rainfall      = float(request.form.get("rainfall", 5))
    
    raw = [temperature, humidity, soil_moisture, rainfall]
    norm = [(v - lo) / (hi - lo) for v, (lo, hi) in zip(raw, _META_RANGES)]
    meta_tensor = torch.tensor([norm], dtype=torch.float32)
    
    # Predict
    from src.evaluation.mc_dropout import mc_predict
    result = mc_predict(_crossattn, img_tensor, meta_tensor, device=device, num_passes=20)
    
    return jsonify({
        "disease": CLASS_NAMES[result["pred_class"]],
        "confidence": round(float(result["confidence"]) * 100, 1),
        "uncertainty": round(float(result["uncertainty"]) * 1000, 3),
        "all_probs": {CLASS_NAMES[i]: round(float(result["mean_probs"][i]) * 100, 1) for i in range(4)}
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# Start ngrok tunnel
public_url = ngrok.connect(5000).public_url
print(f"\n🌐 API URL: {public_url}")
print(f"   Set this as COLAB_API_URL in field_scan.py")
print(f"   Test: curl {public_url}/health")

# Start Flask server
from threading import Thread
Thread(target=lambda: app.run(port=5000, use_reloader=False)).start()
```

**Then on Raspberry Pi:**
```python
# In field_scan.py, update:
COLAB_API_URL = "https://abc123.ngrok.io/predict"  # paste URL from Colab
RUN_LOCAL = False
```

---

## 🗂️ Folder Structure for Raspberry Pi

```
/home/pi/
├── MultiModal-Cane-Disease-Detection/   ← your repo (cloned)
├── sensors/
│   ├── dht22_reader.py
│   ├── soil_moisture_reader.py
│   ├── gps_rainfall_reader.py
│   └── camera_reader.py
├── field_scan.py                        ← main script
├── checkpoints/
│   └── best_model.pt                   ← if running locally
└── field_results/                       ← saved scan JSON files
    ├── scan_20261201_083412.json
    └── scan_20261201_084501.json
```

---

## 📲 Later: Use Captured Field Data to Retrain the Model

Every `scan_XXXXXX.json` file saved by the Raspberry Pi is a **real training sample** with:
- Real leaf photo
- Real temperature, humidity, soil, rainfall
- AI prediction (which you can manually correct if wrong)

Upload these to your Colab and add them to your training dataset — this is **Stage C** of the project!

```python
# Script to convert field scan JSONs to training CSV format
import json, glob, pandas as pd

records = []
for json_file in glob.glob("/home/pi/field_results/*.json"):
    with open(json_file) as f:
        data = json.load(f)
    records.append({
        "image_path": data["photo_path"],
        "temperature": data["metadata"]["temperature"],
        "humidity":    data["metadata"]["humidity"],
        "soil_moisture": data["metadata"]["soil_moisture"],
        "rainfall":    data["metadata"]["rainfall"],
        "label":       data.get("manual_label", data["prediction"]["disease"]),
        # Note: use manual_label if you corrected the AI's prediction
    })

df = pd.DataFrame(records)
df.to_csv("/home/pi/field_training_data.csv", index=False)
print(f"Saved {len(df)} field records as training data")
```

---

## ⚡ Quick Setup Steps (Summary)

```
1. Buy components (₹8,000–11,000 total)
2. Connect all sensors following wiring diagram above
3. Enable SPI + UART + Camera in raspi-config
4. pip install all libraries
5. Copy the 4 sensor files to ~/sensors/
6. Calibrate soil sensor (run calibrate() once)
7. Set your village's default GPS coordinates in gps_rainfall_reader.py
8. Run the Colab API cell → get ngrok URL
9. Paste ngrok URL into field_scan.py
10. Run: python field_scan.py
```

---

## 🌡️ Sensor Accuracy Reference

| Sensor | Measurement | Accuracy | Response Time |
|--------|------------|---------|---------------|
| DHT22 | Temperature | ±0.5°C | 2 seconds |
| DHT22 | Humidity | ±2% RH | 2 seconds |
| Capacitive soil v1.2 | Soil Moisture | ±3% (after calibration) | Instant |
| NEO-6M GPS | Position | ±2.5m | 30s to first fix |
| Open-Meteo API | Rainfall | ±1mm (weather station data) | API call (~500ms) |

> 💡 **Pro tip for the field:** GPS takes 30–60 seconds to get a "fix" (find satellites). Start the script while walking to the field so it's ready when you arrive.
