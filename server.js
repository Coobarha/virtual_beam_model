// server.js
const WebSocket = require("ws");

const WS_CLIENT_PORT = 8080; // 브라우저용
const WS_JETSON_PORT = 8081; // Python/Jetson용

const wssClient = new WebSocket.Server({ port: WS_CLIENT_PORT }, () =>
  console.log("🌐 Browser WS:", WS_CLIENT_PORT)
);

const wssJetson = new WebSocket.Server({ port: WS_JETSON_PORT }, () =>
  console.log("🤖 Jetson WS:", WS_JETSON_PORT)
);

let latest = null;

wssJetson.on("connection", (ws) => {
  console.log("🤖 Jetson connected");
  ws.on("message", (msg) => {
    latest = msg.toString();
    wssClient.clients.forEach((c) => {
      if (c.readyState === WebSocket.OPEN) c.send(latest);
    });
  });
});

wssClient.on("connection", (ws) => {
  console.log("🌐 Browser connected");
  if (latest) ws.send(latest);
});
