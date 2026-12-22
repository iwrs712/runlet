export interface Conversation {
  id: string;
  title: string;
  working_dir: string;
  metadata: Record<string, unknown>;
  state: string;
  running_turn_id: string | null;
  last_outcome: string | null;
  suspended_turn_id: string | null;
  next_event_seq?: number;
  created_at: string;
  updated_at: string;
}

/**
 * One canonical event or live frame. Durable events carry a numeric `seq`;
 * live frames (`delta.text`, `delta.reasoning`, `state`, `notice`, …) have
 * `seq: null`.
 */
export interface RunletEvent {
  seq: number | null;
  turn_id: string | null;
  kind: string;
  role?: string | null;
  at?: string | null;
  data: Record<string, any>;
}

export interface ToolEventData {
  call_id: string;
  name: string;
  status: string;
  input?: unknown;
  output?: unknown;
  duration_ms?: number;
}

export interface TurnEndedData {
  outcome: string;
  reason?: string | null;
  detail?: unknown;
  usage?: Record<string, number>;
  timings?: Record<string, number>;
}

export interface QuestionItem {
  question: string;
  options?: string[];
}

export interface QuestionData {
  kind?: string;
  call_id?: string;
  questions?: QuestionItem[];
  question?: string;
  allow_custom?: boolean;
  [key: string]: unknown;
}

export interface MessageData {
  text?: string;
  reasoning?: string | null;
  final?: boolean;
}

export interface TurnInputPayload {
  type?: string;
  text?: string;
  [key: string]: unknown;
}

export interface LiveDeltas {
  turnId: string;
  text: string;
  reasoning: string;
}

export type ConnectionStatus = "idle" | "connecting" | "live" | "reconnecting" | "offline";

export interface Notice {
  id: number;
  text: string;
  tone: "info" | "warn";
}
