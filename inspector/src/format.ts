import type { RunletEvent, ToolEventData } from "./types";

export function classNames(...values: Array<string | false | null | undefined>): string {
  return values.filter(Boolean).join(" ");
}

export function shortId(value: string | null | undefined, length = 8): string {
  if (!value) return "—";
  return value.length <= length ? value : value.slice(0, length);
}

export function timeOfDay(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

export function relativeTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  const diff = Date.now() - date.getTime();
  if (Number.isNaN(diff)) return "";
  const seconds = Math.round(diff / 1000);
  if (seconds < 45) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  return `${days}d ago`;
}

export function formatDuration(ms: number | undefined | null): string {
  if (ms == null || Number.isNaN(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.round((ms % 60_000) / 1000);
  return `${minutes}m ${seconds}s`;
}

export function formatTokens(value: number | undefined | null): string {
  if (value == null || Number.isNaN(value)) return "—";
  if (value < 1000) return String(value);
  if (value < 1_000_000) return `${(value / 1000).toFixed(value < 10_000 ? 1 : 0)}k`;
  return `${(value / 1_000_000).toFixed(2)}M`;
}

export function formatCount(value: number): string {
  return value.toLocaleString();
}

export function formatIso(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

export function toolSummary(name: string, input: unknown): string {
  if (!input || typeof input !== "object") return "";
  const args = input as Record<string, unknown>;
  let value: unknown;
  switch (name) {
    case "bash":
      value = args.command;
      break;
    case "grep":
      value = args.pattern;
      break;
    case "glob":
      value = args.pattern;
      break;
    default:
      value = args.path ?? args.pattern ?? args.query ?? "";
  }
  const text = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : JSON.stringify(value);
  if (!text) return "";
  return text.length > 140 ? `${text.slice(0, 137)}…` : text;
}

export function toolOutputText(output: unknown): string {
  if (output == null) return "";
  if (typeof output === "string") return output;
  if (typeof output !== "object") return String(output);
  const record = output as Record<string, unknown>;
  const content = record.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const text = content
      .map((part) => {
        if (part && typeof part === "object" && typeof (part as Record<string, unknown>).text === "string") {
          return String((part as Record<string, unknown>).text);
        }
        return "";
      })
      .join("");
    if (text) return text;
  }
  return JSON.stringify(output, null, 2);
}

export function toolCallId(event: RunletEvent): string {
  const data = event.data as Partial<ToolEventData>;
  return String(data.call_id ?? "");
}

export function toolData(event: RunletEvent): Partial<ToolEventData> {
  return event.data as Partial<ToolEventData>;
}

export function noticeText(code: string, data: Record<string, unknown>): string {
  if (code === "model_retry") {
    const attempt = data.attempt ?? "?";
    const max = data.max_attempts ?? "?";
    const throttled = Boolean(data.throttled);
    return `Model call retried (attempt ${attempt}/${max}${throttled ? ", throttled" : ""})`;
  }
  if (code === "turn_recovered") return "Turn recovered from its checkpoint after the previous lease expired";
  return code;
}

export function outcomeLabel(outcome: string): string {
  switch (outcome) {
    case "completed":
      return "completed";
    case "awaiting_input":
      return "awaiting input";
    case "failed":
      return "failed";
    case "cancelled":
      return "cancelled";
    case "interrupted":
      return "interrupted";
    case "running":
      return "running";
    case "idle":
      return "idle";
    default:
      return outcome || "unknown";
  }
}

export function outcomeTone(outcome: string): string {
  switch (outcome) {
    case "completed":
      return "ok";
    case "failed":
      return "danger";
    case "awaiting_input":
      return "warn";
    case "running":
    case "connecting":
      return "active";
    case "cancelled":
    case "interrupted":
      return "muted";
    default:
      return "neutral";
  }
}
