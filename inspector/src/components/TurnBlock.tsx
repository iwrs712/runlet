import type { ReactNode } from "react";
import type {
  Conversation,
  LiveDeltas,
  MessageData,
  RunletEvent,
  TurnEndedData,
  TurnInputPayload,
} from "../types";
import {
  classNames,
  formatCount,
  formatDuration,
  formatTokens,
  shortId,
  timeOfDay,
  toolCallId,
} from "../format";
import { QuestionCard } from "./QuestionCard";
import { StateBadge } from "./StateBadge";
import { ToolCard } from "./ToolCard";

interface TurnBlockProps {
  index: number;
  turnId: string;
  events: RunletEvent[];
  live: LiveDeltas | null;
  conversation: Conversation;
  selectedEvent: RunletEvent | null;
  onSelect: (event: RunletEvent) => void;
  onAnswer: (text: string, input?: Record<string, unknown>) => Promise<boolean>;
}

function isSelected(selected: RunletEvent | null, event: RunletEvent): boolean {
  if (!selected) return false;
  if (selected.seq != null && event.seq != null) return selected.seq === event.seq;
  return selected === event;
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <span className="metric">
      <span className="metric-label">{label}</span>
      <span className="metric-value">{value}</span>
    </span>
  );
}

function UserBubble({
  event,
  payload,
  selected,
  onSelect,
}: {
  event: RunletEvent;
  payload: TurnInputPayload;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}) {
  const isAnswer = payload.type === "answer";
  const text = typeof payload.text === "string" ? payload.text : "";
  return (
    <div
      className={classNames("event-card user-card", selected && "is-selected")}
      onClick={() => onSelect(event)}
    >
      <div className="message-head">
        <span className="avatar avatar-user">U</span>
        <span className="message-role">{isAnswer ? "answer" : "user"}</span>
        <span className="tag">{payload.type ?? "message"}</span>
        {event.at && <span className="event-time">{timeOfDay(event.at)}</span>}
      </div>
      {text ? <div className="message-text">{text}</div> : <div className="muted">(no text)</div>}
    </div>
  );
}

function SteerBubble({
  event,
  selected,
  onSelect,
}: {
  event: RunletEvent;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}) {
  return (
    <div className={classNames("event-card user-card steer-card", selected && "is-selected")} onClick={() => onSelect(event)}>
      <div className="message-head">
        <span className="avatar avatar-user">S</span>
        <span className="message-role">steer</span>
        <span className="tag tag-warn">joined running turn</span>
        {event.at && <span className="event-time">{timeOfDay(event.at)}</span>}
      </div>
      <div className="message-text">{String(event.data.text ?? "")}</div>
    </div>
  );
}

function MessageCard({
  event,
  selected,
  onSelect,
}: {
  event: RunletEvent;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}) {
  const data = event.data as MessageData;
  const text = typeof data.text === "string" ? data.text : "";
  const reasoning = typeof data.reasoning === "string" ? data.reasoning : "";
  const final = data.final !== false;
  if (!text && !reasoning) return null;
  return (
    <div
      className={classNames("event-card message-card", selected && "is-selected", !final && "is-narration")}
      onClick={() => onSelect(event)}
    >
      <div className="message-head">
        <span className="avatar">A</span>
        <span className="message-role">assistant</span>
        {!final && <span className="tag">narration</span>}
        {final && <span className="tag tag-ok">final</span>}
        {event.at && <span className="event-time">{timeOfDay(event.at)}</span>}
      </div>
      {reasoning && (
        <details className="reasoning" onClick={(clickEvent) => clickEvent.stopPropagation()}>
          <summary>Reasoning · {formatCount(reasoning.length)} chars</summary>
          <pre className="reasoning-text">{reasoning}</pre>
        </details>
      )}
      {text && <div className="message-text">{text}</div>}
    </div>
  );
}

function StreamingBubble({ live }: { live: LiveDeltas }) {
  return (
    <div className="event-card message-card streaming-card">
      <div className="message-head">
        <span className="avatar">A</span>
        <span className="message-role">assistant</span>
        <span className="tag tag-active">
          <span className="spinner" aria-hidden="true" />
          streaming
        </span>
      </div>
      {live.reasoning && (
        <div className="reasoning-live">
          <div className="code-label">reasoning (live)</div>
          <pre className="reasoning-text live">{live.reasoning}</pre>
        </div>
      )}
      {live.text ? (
        <div className="message-text live">
          {live.text}
          <span className="caret" aria-hidden="true" />
        </div>
      ) : (
        !live.reasoning && (
          <div className="message-text muted">
            model is thinking<span className="caret" aria-hidden="true" />
          </div>
        )
      )}
    </div>
  );
}

function GenericEventCard({
  event,
  selected,
  onSelect,
}: {
  event: RunletEvent;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}) {
  return (
    <div className={classNames("event-card generic-card", selected && "is-selected")} onClick={() => onSelect(event)}>
      <div className="message-head">
        <span className="tag">{event.kind}</span>
        <span className="event-time">{timeOfDay(event.at)}</span>
      </div>
      <pre className="code-block">{JSON.stringify(event.data, null, 2)}</pre>
    </div>
  );
}

function TurnFooter({
  event,
  selected,
  onSelect,
}: {
  event: RunletEvent;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}) {
  const data = event.data as TurnEndedData;
  const outcome = String(data.outcome ?? "unknown");
  const timings = data.timings ?? {};
  const usage = data.usage ?? {};
  return (
    <div
      className={classNames("event-card turn-ended", selected && "is-selected")}
      onClick={() => onSelect(event)}
    >
      <div className="turn-ended-head">
        <StateBadge state={outcome} size="sm" />
        {data.reason && <span className="reason-tag">{data.reason}</span>}
        <span className="turn-ended-spacer" />
        <span className="event-time">{timeOfDay(event.at)}</span>
      </div>
      <div className="metric-row">
        {timings.duration_ms != null && <Metric label="duration" value={formatDuration(timings.duration_ms)} />}
        {timings.llm_ms != null && <Metric label="llm" value={formatDuration(timings.llm_ms)} />}
        {timings.tool_ms != null && <Metric label="tools" value={formatDuration(timings.tool_ms)} />}
        {timings.model_calls != null && <Metric label="model calls" value={String(timings.model_calls)} />}
        {timings.tool_calls != null && <Metric label="tool calls" value={String(timings.tool_calls)} />}
        {usage.input_tokens != null && <Metric label="in" value={formatTokens(usage.input_tokens)} />}
        {usage.output_tokens != null && <Metric label="out" value={formatTokens(usage.output_tokens)} />}
        {usage.reasoning_tokens != null && <Metric label="reasoning" value={formatTokens(usage.reasoning_tokens)} />}
        {usage.cache_read_tokens != null && <Metric label="cache" value={formatTokens(usage.cache_read_tokens)} />}
      </div>
      {data.detail != null && (
        <details className="turn-detail" onClick={(clickEvent) => clickEvent.stopPropagation()}>
          <summary>detail</summary>
          <pre className="code-block">
            {typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
}

export function TurnBlock({
  index,
  turnId,
  events,
  live,
  conversation,
  selectedEvent,
  onSelect,
  onAnswer,
}: TurnBlockProps) {
  const started = events.find((event) => event.kind === "turn.started");
  const ended = [...events].reverse().find((event) => event.kind === "turn.ended");
  const outcome = ended ? String(ended.data.outcome ?? "unknown") : conversation.running_turn_id === turnId ? "running" : "unknown";
  const input = (started?.data.input ?? {}) as TurnInputPayload;
  const turnLive = live && live.turnId === turnId ? live : null;

  const renderedCalls = new Set<string>();
  const body: ReactNode[] = [];
  for (const event of events) {
    if (event.kind === "turn.started" || event.kind === "turn.ended") continue;
    if (event.kind === "tool") {
      const callId = toolCallId(event);
      if (callId && renderedCalls.has(callId)) continue;
      if (callId) renderedCalls.add(callId);
      const latest = callId
        ? [...events].reverse().find((item) => item.kind === "tool" && toolCallId(item) === callId) ?? event
        : event;
      body.push(
        <ToolCard
          key={`tool-${callId || latest.seq}`}
          event={latest}
          selected={isSelected(selectedEvent, latest)}
          onSelect={onSelect}
        />,
      );
    } else if (event.kind === "message") {
      body.push(
        <MessageCard
          key={`message-${event.seq}`}
          event={event}
          selected={isSelected(selectedEvent, event)}
          onSelect={onSelect}
        />,
      );
    } else if (event.kind === "steer") {
      body.push(
        <SteerBubble
          key={`steer-${event.seq}`}
          event={event}
          selected={isSelected(selectedEvent, event)}
          onSelect={onSelect}
        />,
      );
    } else if (event.kind === "question") {
      const active =
        conversation.state === "awaiting_input" && conversation.suspended_turn_id === turnId;
      body.push(
        <QuestionCard
          key={`question-${event.seq}`}
          event={event}
          active={active}
          selected={isSelected(selectedEvent, event)}
          onSelect={onSelect}
          onAnswer={onAnswer}
        />,
      );
    } else {
      body.push(
        <GenericEventCard
          key={`${event.kind}-${event.seq}`}
          event={event}
          selected={isSelected(selectedEvent, event)}
          onSelect={onSelect}
        />,
      );
    }
  }

  return (
    <section className="turn-block" data-turn-id={turnId}>
      <div className="turn-header">
        <span className="turn-label">Turn {index + 1}</span>
        <code className="turn-id">{shortId(turnId, 10)}</code>
        <span className="turn-line" aria-hidden="true" />
        {outcome === "running" ? (
          <StateBadge state="running" size="sm" spinning />
        ) : ended ? (
          <StateBadge state={outcome} size="sm" />
        ) : null}
      </div>

      {started && (
        <UserBubble
          event={started}
          payload={input}
          selected={isSelected(selectedEvent, started)}
          onSelect={onSelect}
        />
      )}
      {body}
      {turnLive && <StreamingBubble live={turnLive} />}
      {!ended && conversation.running_turn_id === turnId && !turnLive && (
        <div className="turn-waiting">
          <span className="spinner" aria-hidden="true" />
          turn in progress…
        </div>
      )}
      {ended && <TurnFooter event={ended} selected={isSelected(selectedEvent, ended)} onSelect={onSelect} />}
    </section>
  );
}

