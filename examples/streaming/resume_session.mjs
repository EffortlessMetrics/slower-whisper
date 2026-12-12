// Node.js 22+. This example holds the token in memory and sends no credentials in URLs.
// Each PONG confirms the preceding chunk before the next read from the file.
import { createReadStream } from "node:fs";

const origin = new URL(process.argv[2] ?? "http://127.0.0.1:8000");
const reservation = await fetch(new URL("/stream/sessions", origin), { method: "POST" });
if (!reservation.ok) throw new Error("Reservation failed with HTTP " + reservation.status);
const session = await reservation.json();
const url = new URL(session.websocket_url, origin);
url.protocol = origin.protocol === "https:" ? "wss:" : "ws:";

const source = process.argv[3]
  ? createReadStream(process.argv[3], { highWaterMark: 32_000 })
  : [Buffer.alloc(16_000), Buffer.alloc(16_000)];
let cursor = 0;
let sequence = 0;
let epoch = 0;
let socket;
let ended = false;

async function exchange(message, expected) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(new Error("Timeout waiting for " + expected)), 30_000);
    function finish(error) {
      clearTimeout(timer);
      socket.onmessage = socket.onclose = socket.onerror = null;
      if (error) reject(error);
      else resolve();
    }
    socket.onclose = (event) => finish(new Error("Closed before " + expected + " (code " + event.code + ")"));
    socket.onerror = (failure) => finish(failure.error ?? new Error("Socket error while waiting for " + expected));
    socket.onmessage = ({ data }) => {
      try {
        const event = JSON.parse(data);
        if (event.type === "ERROR") throw new Error(event.payload.code);
        if (event.stream_id !== session.session_id || event.event_id <= cursor) {
          throw new Error("Stream or event order changed");
        }
        if (event.type === "SESSION_STARTED") {
          if (event.payload.attachment_epoch <= epoch) throw new Error("Invalid attachment");
          session.attach_token = event.payload.attach_token;
          epoch = event.payload.attachment_epoch;
          console.log("Attached at epoch", epoch);
        } else if (event.type === "FINALIZED") {
          console.log(event.segment_id, event.payload.text);
        } else if (event.type === "PONG" && event.payload.last_audio_sequence !== sequence) {
          throw new Error("Audio sequence mismatch");
        } else if (event.type === "SESSION_ENDED") {
          ended = true;
          console.log("Chunks processed", event.payload.stats.chunks_received);
        }
        cursor = event.event_id;
        if (event.type === expected) finish();
      } catch (error) {
        finish(error);
      }
    };
    for (const frame of message) socket.send(JSON.stringify(frame));
  });
}

async function attach() {
  socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("Could not open WebSocket"));
  });
  await exchange([{
    type: "RESUME_SESSION",
    session_id: session.session_id,
    attach_token: session.attach_token,
    last_event_id: cursor,
  }], "SESSION_STARTED");
}

try {
  await attach();
  for await (const chunk of source) {
    await exchange([
      { type: "AUDIO_CHUNK", data: chunk.toString("base64"), sequence: ++sequence },
      { type: "PING", timestamp: Date.now() },
    ], "PONG");
    if (sequence === 1) {
      await new Promise((resolve) => {
        socket.onclose = resolve;
        socket.close();
      });
      // Wait for the process to release the preceding writer's claim.
      const status = new URL("/stream/sessions/" + session.session_id, origin);
      for (let i = 0; i < 50; i++) {
        const response = await fetch(status, {
          headers: { Authorization: "Bearer " + session.attach_token },
        });
        if (!response.ok) throw new Error("Session unavailable");
        if ((await response.json()).status === "disconnected") break;
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
      await attach();
    }
  }
  await exchange([{ type: "END_SESSION" }], "SESSION_ENDED");
} finally {
  if (!ended) socket?.close();
}
