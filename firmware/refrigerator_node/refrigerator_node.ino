/*
===========================================================
SMART REFRIGERATOR MONITORING SYSTEM (CLOUD VERSION)
ESP32 + DHT11 + MQ135 + MQ136 + MQ137 + ThingSpeak

Features:
1. Sends temperature, humidity, gas data to ThingSpeak cloud
2. Alerts if refrigerator unsafe
3. Detects food spoilage gases
4. Cloud monitoring from mobile/laptop

Required Libraries:
1. WiFi.h
2. ThingSpeak.h
3. DHT sensor library

===========================================================
*/

#include <WiFi.h>
#include <ThingSpeak.h>
#include <DHT.h>

// ---------------- WIFI DETAILS ----------------
const char* ssid = "wifiname";
const char* password = "wifi_password";

// ---------------- THINGSPEAK ----------------
unsigned long channelID = channelid;
const char* writeAPIKey = "writeapikey";

WiFiClient client;

// ---------------- SENSOR PINS ----------------
#define DHTPIN     4
#define DHTTYPE    DHT11

#define MQ135_PIN  34
#define MQ136_PIN  35
#define MQ137_PIN  32

#define BUZZER_PIN 26
#define LED_PIN    23



DHT dht(DHTPIN, DHTTYPE);

// ---------------- LIMITS ----------------
float maxTemp = 8.0;
float minTemp = 1.0;

int mq135Threshold = 100;
int mq136Threshold = 5;
int mq137Threshold = 25;

// ==================================================
void setup() {
  Serial.begin(115200);

  dht.begin();

  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);

  WiFi.begin(ssid, password);

  Serial.println("Connecting WiFi...");

  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.print(".");
  }

  Serial.println("\nWiFi Connected");

  ThingSpeak.begin(client);

  Serial.println("ThingSpeak Ready");
}

// ==================================================
void loop() {

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

float mq135 = analogRead(MQ135_PIN) * 100.0 / 1800.0;   // ppm approx
float mq136 = analogRead(MQ136_PIN) * 10.0  / 1500.0;   // ppm approx
float mq137 = analogRead(MQ137_PIN) * 25.0  / 1700.0;   // ppm approx

  bool alert = false;
  String statusMsg = "Normal";

  // ------------------------------------------
  // CHECK CONDITIONS
  // ------------------------------------------
  if (temperature > maxTemp || temperature < minTemp) {
    alert = true;
    statusMsg = "Unsafe Temp";
  }

  if (mq135 > mq135Threshold ||
      mq136 > mq136Threshold ||
      mq137 > mq137Threshold) {
    alert = true;
    statusMsg = "Food Spoilage Gas Detected";
  }

  // ------------------------------------------
  // LOCAL ALERT
  // ------------------------------------------
  if (alert) {
    digitalWrite(LED_PIN, HIGH);

    digitalWrite(BUZZER_PIN, HIGH);
    delay(500);
    digitalWrite(BUZZER_PIN, LOW);
  }
  else {
    digitalWrite(LED_PIN, LOW);
  }

  // ------------------------------------------
  // SEND TO THINGSPEAK
  // ------------------------------------------
  ThingSpeak.setField(1, temperature);
  ThingSpeak.setField(2, humidity);
  ThingSpeak.setField(3, mq135);
  ThingSpeak.setField(4, mq136);
  ThingSpeak.setField(5, mq137);
  ThingSpeak.setField(6, alert);      // 0 or 1
  ThingSpeak.setStatus(statusMsg);

  int response = ThingSpeak.writeFields(channelID, writeAPIKey);

  if (response == 200) {
    Serial.println("Data sent to ThingSpeak");
  } else {
    Serial.print("Upload Failed. Error: ");
    Serial.println(response);
  }

  // ------------------------------------------
  // SERIAL MONITOR
  // ------------------------------------------
  Serial.println("-------------------------");
  Serial.print("Temp: "); Serial.println(temperature);
  Serial.print("Humidity: "); Serial.println(humidity);
  Serial.print("MQ135: "); Serial.println(mq135);
  Serial.print("MQ136: "); Serial.println(mq136);
  Serial.print("MQ137: "); Serial.println(mq137);
  Serial.print("Status: "); Serial.println(statusMsg);

  delay(20000);   // ThingSpeak minimum 15 sec
}