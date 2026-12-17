# Standalone AI Proctoring Dashboard

This React/Vite application provides the local webcam and standalone frame-analysis interface.
It does not contain LMS identity data or server credentials.

## Requirements

- Node.js 22 or newer
- A running FastAPI service
- Browser webcam permission

## Setup

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev -- --host 127.0.0.1
```

The default API URL is `http://127.0.0.1:8001`. Override it with:

```env
VITE_PROCTORING_API_URL=http://127.0.0.1:8001
```

Never place `PROCTORING_API_KEY`, database credentials, or other secrets in a `VITE_*` variable.

## Build

```powershell
npm run build
```
