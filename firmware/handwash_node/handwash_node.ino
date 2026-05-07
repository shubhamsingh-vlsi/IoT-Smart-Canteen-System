/*
===========================================================
SMART HAND WASH TIMER NODE
FINAL VERSION (NO FIELD 4)

ThingSpeak Fields Used:
Field 7 = Washing Time (seconds)
Field 8 = Wash Count

Features:
1. PIR detects hand motion
2. Starts wash session automatically
3. Ends after 3 sec no motion
4. Non-blocking ThingSpeak upload (20 sec rule)
5. Stores latest wash data until upload allowed
6. Accurate timing in seconds
===========================================================
*/

#include <WiFi.h>
#include <ThingSpeak.h>

// ---------------- WIFI ----------------
const char* ssid = "wifi_name";
const char* password = "wifi_password";

// ---------------- THINGSPEAK ----------------
unsigned long channelID = channelid;
const char* writeAPIKey = "writeapikey";

WiFiClient client;

// ---------------- PINS ----------------
#define PIR_PIN   27
#define LED_PIN   23

// ---------------- SESSION ----------------
bool washing = false;

unsigned long startTime = 0;
unsigned long lastMotion = 0;

const unsigned long holdTime    = 3000;   // 3 sec
const unsigned long maxWashTime = 60000;  // 60 sec

// ---------------- THINGSPEAK ----------------
unsigned long lastUploadTime = 0;
const unsigned long uploadInterval = 20000;

// ---------------- MEMORY ----------------
bool pendingUpload = false;

int pendingWashTime = 0;
int washCount = 0;

// ==================================================
void sendToThingSpeak() {

  // Clear unused fields
  ThingSpeak.setField(1, "");
  ThingSpeak.setField(2, "");
  ThingSpeak.setField(3, "");
  ThingSpeak.setField(4, "");
  ThingSpeak.setField(5, "");
  ThingSpeak.setField(6, "");

  // Active fields only
  ThingSpeak.setField(7, pendingWashTime);
  ThingSpeak.setField(8, washCount);

  if (pendingWashTime >= 20)
    ThingSpeak.setStatus("Good Hand Wash");
  else
    ThingSpeak.setStatus("Too Short");

  int response =
  ThingSpeak.writeFields(channelID, writeAPIKey);

  if (response == 200) {

    Serial.println("Uploaded Successfully");
    Serial.print("Field7 Wash Time = ");
    Serial.println(pendingWashTime);

    Serial.print("Field8 Wash Count = ");
    Serial.println(washCount);

    pendingUpload = false;
    lastUploadTime = millis();
  }
  else {

    Serial.print("Upload Failed: ");
    Serial.println(response);
  }
}

// ==================================================
void setup() {

  Serial.begin(115200);

  pinMode(PIR_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);

  digitalWrite(LED_PIN, LOW);

  WiFi.begin(ssid, password);

  Serial.println("Connecting WiFi...");

  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.print(".");
  }

  Serial.println("\nWiFi Connected");

  ThingSpeak.begin(client);

  Serial.println("System Ready");
}

// ==================================================
void loop() {

  unsigned long now = millis();

  // ------------------------------------------------
  // Upload pending data if 20 sec passed
  // ------------------------------------------------
  if (pendingUpload &&
      (now - lastUploadTime >= uploadInterval)) {

    sendToThingSpeak();
  }

  // ------------------------------------------------
  // Read PIR
  // ------------------------------------------------
  int motion = digitalRead(PIR_PIN);

  if (motion == HIGH) {

    if (!washing) {

      washing = true;
      startTime = now;
      washCount++;

      Serial.println("------------------");
      Serial.println("Hand Wash Started");
    }

    lastMotion = now;
    digitalWrite(LED_PIN, HIGH);
  }

  // ------------------------------------------------
  // Session Running
  // ------------------------------------------------
  if (washing) {

    unsigned long duration = now - startTime;

    if ((now - lastMotion > holdTime) ||
        (duration >= maxWashTime)) {

      washing = false;
      digitalWrite(LED_PIN, LOW);

      int washTime = duration / 1000;

      pendingWashTime = washTime;
      pendingUpload = true;

      Serial.println("------------------");
      Serial.print("Wash Time: ");
      Serial.print(washTime);
      Serial.println(" sec");

      if (now - lastUploadTime >= uploadInterval) {
        sendToThingSpeak();
      }
      else {
        Serial.println("Saved in memory. Waiting for slot.");
      }
    }
  }

  delay(50);
}