import { useEffect, useState } from "react";
import type { Conversation, RunletEvent } from "../types";
import { classNames, formatIso, shortId, timeOfDay } from "../format";
import { Icon } from "./Icon";

interface InspectorPanelProps {
  open: boolean;
  event: RunletEvent | null;
  conversation: Conversation | null;
  onClose: () => void;
}

type Tab = "event" | "conversation";

export function InspectorPanel({ open, event, conversation, onClose }: InspectorPanelProps) {
  const [tab, setTab] = useState<Tab>("event");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (event) setTab("event");
  }, [event]);

  useEffect(() => {
    setCopied(false);
  }, [event, tab]);

  const copyJson = async () => {
    if (!event) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(event, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      // clipboard unavailable (non-secure context)
    }
  };

  const metadata = conversation ? JSON.stringify(conversation.metadata ?? {}, null, 2) : "{}";
  const eventJson = event ? JSON.stringify(event, null, 2) : "";

  return (
    <aside className={classNames("inspector-panel", open && "is-open")} aria-label="Raw inspector">
      <div className="inspector-head">
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "event"}
            className={classNames("tab", tab === "event" && "is-active")}
            onClick={() => setTab("event")}
          >
            Event
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "conversation"}
            className={classNames("tab", tab === "conversation" && "is-active")}
            onClick={() => setTab("conversation")}
          >
            Conversation
          </button>
        </div>
        <button type="button" className="icon-button subtle" onClick={onClose} aria-label="Close inspector">
          <Icon name="x" />
        </button>
      </div>

      <div className="inspector-body">
        {tab === "event" && (
          <>
            {!event && (
              <div className="inspector-empty">
                <div className="empty-icon">
                  <Icon name="panel" size={20} />
                </div>
                <p>Click any event card in the timeline to inspect its raw JSON envelope.</p>
              </div>
            )}
            {event && (
              <>
                <div className="inspector-event-meta">
                  <div className="inspector-event-title">
                    <span className="tag tag-accent">{event.kind}</span>
                    {event.seq != null && <span className="tag">seq {event.seq}</span>}
                    {event.role && <span className="tag tag-muted">{event.role}</span>}
                  </div>
                  <div className="inspector-sub">
                    {event.turn_id && <code title={event.turn_id}>turn {shortId(event.turn_id, 12)}</code>}
                    {event.at && <span title={formatIso(event.at)}>{timeOfDay(event.at)}</span>}
                  </div>
                  <button type="button" className="button ghost small" onClick={() => void copyJson()}>
                    <Icon name="copy" size={12} />
                    {copied ? "Copied" : "Copy JSON"}
                  </button>
                </div>
                <pre className="json-view">{eventJson}</pre>
              </>
            )}
          </>
        )}

        {tab === "conversation" && (
          <>
            {!conversation && <div className="inspector-empty">No conversation selected.</div>}
            {conversation && (
              <>
                <dl className="kv-list">
                  <dt>id</dt>
                  <dd>
                    <code>{conversation.id}</code>
                  </dd>
                  <dt>title</dt>
                  <dd>{conversation.title}</dd>
                  <dt>state</dt>
                  <dd>{conversation.state}</dd>
                  <dt>working dir</dt>
                  <dd>
                    <code>{conversation.working_dir}</code>
                  </dd>
                  <dt>running turn</dt>
                  <dd>
                    <code>{conversation.running_turn_id ?? "—"}</code>
                  </dd>
                  <dt>suspended turn</dt>
                  <dd>
                    <code>{conversation.suspended_turn_id ?? "—"}</code>
                  </dd>
                  <dt>last outcome</dt>
                  <dd>{conversation.last_outcome ?? "—"}</dd>
                  <dt>created</dt>
                  <dd>{formatIso(conversation.created_at)}</dd>
                  <dt>updated</dt>
                  <dd>{formatIso(conversation.updated_at)}</dd>
                </dl>
                <div className="code-section">
                  <div className="code-label">metadata</div>
                  <pre className="json-view">{metadata}</pre>
                </div>
              </>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
