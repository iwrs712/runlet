import type { Conversation, RunletEvent } from "./types";

export const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  };
  if (init?.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") message = body.detail;
      else if (body.detail !== undefined) message = JSON.stringify(body.detail);
    } catch {
      // keep the status line
    }
    throw new ApiError(response.status, message);
  }
  return (await response.json()) as T;
}

export interface SubmitResult {
  conversation_id: string;
  turn_id: string;
  accepted_sequence: number;
  idempotent: boolean;
}

export interface SteerResult {
  conversation_id: string;
  turn_id: string;
  steered: boolean;
  accepted_sequence: number;
  idempotent: boolean;
}

export interface CancelResult {
  conversation_id: string;
  cancelled: boolean;
  turn_id: string | null;
}

export const api = {
  health: () => request<{ status: string; instance_id: string }>("/health"),

  async listConversations(signal?: AbortSignal): Promise<Conversation[]> {
    const body = await request<{ conversations: Conversation[] }>("/conversations", { signal });
    return body.conversations;
  },

  createConversation(body: { title?: string; metadata?: Record<string, unknown> } = {}): Promise<Conversation> {
    return request<Conversation>("/conversations", { method: "POST", body: JSON.stringify(body) });
  },

  getConversation(conversationId: string, signal?: AbortSignal): Promise<Conversation> {
    return request<Conversation>(`/conversations/${encodeURIComponent(conversationId)}`, { signal });
  },

  async getEvents(
    conversationId: string,
    after = 0,
    limit = 1000,
    signal?: AbortSignal,
  ): Promise<RunletEvent[]> {
    const params = new URLSearchParams({ after: String(after), limit: String(limit) });
    const body = await request<{ events: RunletEvent[] }>(
      `/conversations/${encodeURIComponent(conversationId)}/events?${params}`,
      { signal },
    );
    return body.events;
  },

  async loadAllEvents(conversationId: string, signal?: AbortSignal): Promise<RunletEvent[]> {
    const collected: RunletEvent[] = [];
    let cursor = 0;
    for (let page = 0; page < 50; page += 1) {
      const batch = await api.getEvents(conversationId, cursor, 1000, signal);
      if (batch.length === 0) break;
      collected.push(...batch);
      const last = batch[batch.length - 1];
      if (last.seq == null || batch.length < 1000) break;
      cursor = last.seq;
    }
    return collected;
  },

  submitTurn(
    conversationId: string,
    text: string,
    turnId?: string,
    input?: Record<string, unknown>,
  ): Promise<SubmitResult> {
    const payload: Record<string, unknown> = { text };
    if (turnId) payload.turn_id = turnId;
    if (input) payload.input = input;
    return request<SubmitResult>(`/conversations/${encodeURIComponent(conversationId)}/turns`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  steer(conversationId: string, text: string): Promise<SteerResult> {
    return request<SteerResult>(`/conversations/${encodeURIComponent(conversationId)}/steer`, {
      method: "POST",
      body: JSON.stringify({ text }),
    });
  },

  cancelTurn(conversationId: string): Promise<CancelResult> {
    return request<CancelResult>(`/conversations/${encodeURIComponent(conversationId)}/cancel`, {
      method: "POST",
    });
  },

  recoverStale(now?: number): Promise<{ recovered: number }> {
    return request<{ recovered: number }>("/maintenance/recover", {
      method: "POST",
      body: JSON.stringify(now === undefined ? {} : { now }),
    });
  },
};

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}
