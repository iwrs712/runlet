import { API_BASE } from "./api";
import type { RunletEvent } from "./types";

export interface StreamCallbacks {
  onOpen?: () => void;
  onFrame: (frame: RunletEvent) => void;
}

export class StreamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StreamError";
  }
}

function findBoundary(buffer: string): { index: number; length: number } | null {
  const lf = buffer.indexOf("\n\n");
  const crlf = buffer.indexOf("\r\n\r\n");
  if (lf === -1 && crlf === -1) return null;
  if (crlf !== -1 && (lf === -1 || crlf < lf)) return { index: crlf, length: 4 };
  return { index: lf, length: 2 };
}

function parseFrame(block: string): RunletEvent | null {
  let eventName = "";
  const dataLines: string[] = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith(":")) continue; // keepalive / comment
    if (line.startsWith("event:")) eventName = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (dataLines.length === 0) return null;
  try {
    const parsed = JSON.parse(dataLines.join("\n")) as RunletEvent;
    if (!parsed.kind) parsed.kind = eventName;
    return parsed;
  } catch {
    return null;
  }
}

/**
 * Read one SSE response from `GET /conversations/{id}/stream`.
 *
 * Resolves when the server closes the stream; throws on transport loss so the
 * caller can reconnect from the last durable sequence number.
 */
export async function consumeEventStream(
  conversationId: string,
  after: number,
  signal: AbortSignal,
  callbacks: StreamCallbacks,
): Promise<void> {
  const url = `${API_BASE}/conversations/${encodeURIComponent(conversationId)}/stream?after=${after}`;
  const response = await fetch(url, {
    cache: "no-store",
    headers: { Accept: "text/event-stream" },
    signal,
  });
  if (!response.ok || !response.body) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // keep the status line
    }
    throw new StreamError(detail);
  }
  callbacks.onOpen?.();
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      while (true) {
        const boundary = findBoundary(buffer);
        if (!boundary) break;
        const block = buffer.slice(0, boundary.index);
        buffer = buffer.slice(boundary.index + boundary.length);
        const frame = parseFrame(block);
        if (frame) callbacks.onFrame(frame);
      }
    }
  } finally {
    reader.releaseLock();
  }
}
