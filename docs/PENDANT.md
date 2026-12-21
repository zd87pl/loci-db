# The pendant: a spatial memory you can wear

Wearable ESP32 thin-client prototype. Protocol and measurements: [ESP32_THIN_CLIENT_DEMO.md](ESP32_THIN_CLIENT_DEMO.md). Board firmware: [`../firmware/esp32-p4-client/`](../firmware/esp32-p4-client/).

The question that started this repository was not about robots. It was *"where did I put my cup?"*, asked by people who cannot see the cup. A phone in the hand is not an answer to that; something worn and hands-free is. So the room assistant was shrunk onto a board you can hang around a neck.

```mermaid
flowchart LR
  subgraph board ["ESP32-P4 board on the neck"]
    CAM["OV5647 camera<br/>1280x960, 2 fps JPEG"] --> LINK
    MIC["microphone<br/>push-to-talk"] --> LINK["HTTPS keep-alive<br/>device token"]
    SD[("microSD<br/>backlog, cached answers,<br/>dataset")] <--> LINK
    SD --> SR["ESP-SR MultiNet7<br/>on-device commands"]
    SR --> SPK["speaker"]
  end
  LINK -->|"LAN or Cloudflare Tunnel"| YOLO
  subgraph host ["Host: laptop, Pi or server"]
    YOLO["YOLOv8n"] --> LOCI[("LOCI spatial memory")]
    STT["faster-whisper"] --> ANSWER["answer in words"]
    LOCI --> ANSWER --> TTS["TTS as 16 kHz PCM"]
  end
  TTS --> SPK
```

**What the prototype does today** (Waveshare ESP32-P4-NANO: ESP32-P4, 32 MB PSRAM, OV5647 camera, ES8311 codec with speaker and microphone, ESP32-C6 for Wi-Fi):

- Streams 1280×960 frames to the host at 2 fps over one keep-alive connection, with the host running detection, the LOCI memory, speech-to-text and text-to-speech. Nothing heavy runs on the pendant board.
- Push the button, ask *"where is my cup?"*, and the answer plays from the board's speaker about 1.3 s after you let go.
- **Loses the network and keeps working.** Frames are stored on the microSD card and uploaded later with their original timestamps, so the memory has no holes. The spoken summary of the memory and one spoken answer per remembered object are cached on the card. An on-device recogniser (Espressif's MultiNet7, no wake word, no cloud) understands *"where is my cup"* for every remembered object and plays the cached answer, host or no host.
- **Reaches its host from anywhere.** The host sits behind a Cloudflare Tunnel; the board talks HTTPS with a device token and switches between the LAN address and the public hostname from its console, no reflash. From outside the LAN only the board's endpoints exist; the rest of the demo stays private.
- Records every Nth frame with its detections as a training set, and a tool turns that into a YOLO dataset to fine-tune a detector on *your* objects.

**Measured on the desk** (all numbers from the logs, details in the [thin-client doc](ESP32_THIN_CLIENT_DEMO.md) and the [board README](../firmware/esp32-p4-client/README.md)):

| Path | Result |
|:--|:--|
| Frame round trip on the LAN | 70 to 240 ms per 110 to 140 kB frame |
| Frame round trip through the Cloudflare Tunnel | about 200 to 400 ms, TLS verified against the IDF certificate bundle |
| Host detection | YOLOv8n, 74 ms per frame at inference size 960 on an M-series laptop |
| Typed or spoken question, answer playing on the board | about 1.3 s after the question |
| On-device recognition with the host switched off | *"where is my cup"* recognised with p = 0.81 in 730 ms on 4 s of audio, cached answer played from the card |
| Outage | frames to the card, uploaded on reconnect; six hundred backlog frames drained while live frames kept flowing |

**What it is not yet.** This is a development board with a camera ribbon, not a product: no enclosure, no battery measurement, no clinical or user study. The detector knows the 80 COCO classes, so it finds cups and scissors but not keys or glasses; open-vocabulary detection is the next quality step. The next hardware stage is a phone-tethered pendant, then a standalone one on LTE.

**Other boards.** The same host protocol and most of the firmware also run on ESP32-S3 camera boards (Meshnology W11, Seeed XIAO ESP32S3 Sense) in [`../firmware/esp32-s3-client/`](../firmware/esp32-s3-client/), which share the host link, microSD memory and offline commands with the P4 through [`../firmware/common/`](../firmware/common/); [MESHOLOGY_EVALUATION.md](MESHOLOGY_EVALUATION.md) measures the S3 against the P4 as a pendant base. A smaller PlatformIO sketch in [`../firmware/esp32-cam-client/`](../firmware/esp32-cam-client/) streams frames and plays answers from an AI-Thinker ESP32-CAM, XIAO Sense or Freenove S3 CAM without the offline features.

**If you would wear one, or build one.** Everything needed to reproduce the prototype is here: firmware, host, protocol, pin maps, the pitfalls I hit on the way (several of them in ESP-IDF itself). Tell me in [Discussions](https://github.com/zd87pl/loci-db/discussions) what you would need from a pendant; that conversation decides whether this becomes a kit or a crowdfunded device.
