\# IoT-Based Smart Canteen Monitoring System



An intelligent multi-node IoT ecosystem for hygiene and food safety monitoring using ESP32, Raspberry Pi, OpenCV, Flask, and ThingSpeak cloud integration.



\---



\# System Overview



This project implements a smart canteen monitoring platform capable of:



\- PPE compliance monitoring

\- Refrigerator safety monitoring

\- Hand-wash duration tracking

\- Real-time cloud analytics

\- Web dashboard visualization

\- Violation alert generation



The system integrates Computer Vision, IoT sensing, cloud computing, and dashboard analytics into a unified architecture for smart hygiene monitoring.



\---



\# System Architecture



!\[Architecture](images/system\_architecture.png)



\---



\# Hardware Setup



!\[Hardware](images/hardware\_setup.png)



\---



\# Main Dashboard



!\[Dashboard](images/main\_dashboard\_view.png)



\---



\# PPE Detection System



!\[PPE](images/ppe\_detection.png)



\---



\# Refrigerator Monitoring Dashboard



!\[Fridge](images/refrigerator\_dashboard.png)



\---



\# Hand-Wash Monitoring Dashboard



!\[Handwash](images/handwash\_dashboard.png)



\---



\# ThingSpeak Cloud Analytics



!\[ThingSpeak](images/thingspeak\_dashboard.png)



\---



\# Key Features



\## PPE Compliance Monitoring

\- Real-time mask detection

\- Glove compliance detection

\- OpenCV + MediaPipe pipeline

\- Live compliance analytics

\- Violation logging

\- Camera-based monitoring



\## Refrigerator Monitoring

\- Temperature monitoring

\- Humidity monitoring

\- MQ135 air quality sensing

\- MQ136 sulfur gas sensing

\- MQ137 ammonia gas sensing

\- Real-time refrigerator violation alerts



\## Hand-Wash Monitoring

\- PIR-based motion sensing

\- Handwash duration measurement

\- Compliance validation

\- Wash analytics dashboard

\- Real-time logging



\## Cloud \& Dashboard Integration

\- ThingSpeak cloud analytics

\- Flask-based control dashboard

\- Real-time sensor visualization

\- Historical trend analysis

\- Alert monitoring system

\- Multi-node monitoring interface



\---



\# Hardware Used



\- ESP32 DevKit V1

\- Raspberry Pi

\- USB Camera

\- PIR Motion Sensor

\- DHT11 Temperature/Humidity Sensor

\- MQ135 Air Quality Sensor

\- MQ136 Sulfur Gas Sensor

\- MQ137 Ammonia Gas Sensor

\- Breadboard and LEDs

\- 5V USB Power Supply



\---



\# Software Stack



| Technology | Purpose |

|---|---|

| Python | Backend \& AI processing |

| Flask | Web dashboard |

| OpenCV | Computer vision |

| MediaPipe | Hand/face tracking |

| ThingSpeak | Cloud analytics |

| Arduino IDE | ESP32 firmware |

| HTML/CSS/JavaScript | Frontend visualization |



\---



\# Folder Structure



```text

IoT-Smart-Canteen-System/

│

├── firmware/

│   ├── refrigerator\_node.ino

│   └── handwash\_node.ino

│

├── raspberry\_pi/

│   └── detectr\_host.py

│

├── web\_visualization/

│   └── smart\_canteen\_3d.html

│

├── images/

│   ├── system\_architecture.png

│   ├── hardware\_setup.png

│   ├── main\_dashboard\_view.png

│   ├── ppe\_detection.png

│   ├── refrigerator\_dashboard.png

│   ├── handwash\_dashboard.png

│   └── thingspeak\_dashboard.png

│

├── docs/

│   ├── IoT\_Smart\_Canteen\_Report.pdf

│   └── IoT\_Smart\_Canteen\_Presentation.pdf

│

├── requirements.txt

├── README.md

└── .gitignore

```



\---



\# PPE Detection Pipeline



Camera Frame → Face Detection → Hand Detection → Mask Verification → Glove Verification → Compliance Decision → Dashboard \& Cloud Upload



\---



\# Dashboard Features



\- Live sensor monitoring

\- Compliance analytics

\- Refrigerator violation alerts

\- Historical trends visualization

\- Camera stream integration

\- Handwash analytics

\- Cloud synchronization

\- Multi-node monitoring dashboard



\---



\# Cloud Integration



The system uploads:

\- temperature data

\- humidity data

\- gas sensor readings

\- handwash metrics

\- compliance analytics



to ThingSpeak cloud for centralized monitoring and analytics.



\---



\# Future Enhancements



\- Mobile app integration

\- Telegram/WhatsApp alerts

\- Face recognition

\- Predictive spoilage analytics

\- Multi-canteen deployment

\- Edge AI acceleration

\- Database integration

\- Role-based access control



\---



\# Authors



\- Jagath S Das

\- Shubham Singh

\- Xwin J Thomas



\---



\# License



This project is licensed under the MIT License.

