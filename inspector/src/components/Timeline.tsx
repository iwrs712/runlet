import { useEffect, useMemo, useRef } from "react";
import type { Conversation, LiveDeltas, RunletEvent } from "../types";
import { TurnBlock } from "./TurnBlock";
import { Icon } from "./Icon";

interface TimelineProps {
  conversation: Conversation;
  events: RunletEvent[];
  live: LiveDeltas | null;
  loading: boolean;
  selectedEvent: RunletEvent | null;
  onSelect: (event: RunletEvent) => void;
  onAnswer: (text: string, input?: Record<string, unknown>) => Promise<boolean>;
}

interface TurnGroup {
  id: string;
  events: RunletEvent[];
}

export function Timeline({
  conversation,
  events,
  live,
  loading,
  selectedEvent,
  onSelect,
  onAnswer,
}: TimelineProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const liveTurnId = live?.turnId ?? null;

  const groups = useMemo<TurnGroup[]>(() => {
    const sorted = [...events].sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
    const map = new Map<string, TurnGroup>();
    for (const event of sorted) {
      const id = event.turn_id ?? "";
      let group = map.get(id);
      if (!group) {
        group = { id, events: [] };
        map.set(id, group);
      }
      group.events.push(event);
    }
    if (liveTurnId && !map.has(liveTurnId)) {
      map.set(liveTurnId, { id: liveTurnId, events: [] });
    }
    return [...map.values()];
  }, [events, liveTurnId]);

  useEffect(() => {
    stickRef.current = true;
    const element = scrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [conversation.id]);

  useEffect(() => {
    if (!stickRef.current) return;
    const element = scrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [events.length, live?.text, live?.reasoning]);

  const onScroll = () => {
    const element = scrollRef.current;
    if (!element) return;
    stickRef.current = element.scrollHeight - element.scrollTop - element.clientHeight < 160;
  };

  return (
    <div className="timeline" ref={scrollRef} onScroll={onScroll}>
      {loading && events.length === 0 && (
        <div className="timeline-placeholder">
          <span className="spinner" aria-hidden="true" />
          Loading events…
        </div>
      )}
      {!loading && events.length === 0 && (
        <div className="timeline-empty">
          <div className="empty-icon">
            <Icon name="terminal" size={22} />
          </div>
          <h3>No events yet</h3>
          <p>Send a message in the composer below to admit the first turn and watch the durable event log fill in.</p>
        </div>
      )}
      <div className="timeline-inner">
        {groups.map((group, index) => (
          <TurnBlock
            key={group.id || `turn-${index}`}
            index={index}
            turnId={group.id}
            events={group.events}
            live={live}
            conversation={conversation}
            selectedEvent={selectedEvent}
            onSelect={onSelect}
            onAnswer={onAnswer}
          />
        ))}
      </div>
    </div>
  );
}
