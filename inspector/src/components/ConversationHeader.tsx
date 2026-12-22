import type { ConnectionStatus, Conversation } from "../types";
import { classNames, shortId } from "../format";
import { Icon } from "./Icon";
import { StateBadge } from "./StateBadge";

interface HeaderProps {
  conversation: Conversation;
  connection: ConnectionStatus;
  inspectorOpen: boolean;
  onCancel: () => void;
  onRecover: () => void;
  onRefresh: () => void;
  onToggleInspector: () => void;
  onOpenSidebar: () => void;
  busy: boolean;
}

function connectionText(connection: ConnectionStatus): string {
  switch (connection) {
    case "live":
      return "live";
    case "connecting":
      return "connecting";
    case "reconnecting":
      return "reconnecting";
    case "offline":
      return "offline";
    default:
      return "idle";
  }
}

export function ConversationHeader({
  conversation,
  connection,
  inspectorOpen,
  onCancel,
  onRecover,
  onRefresh,
  onToggleInspector,
  onOpenSidebar,
  busy,
}: HeaderProps) {
  const cancellable = conversation.state === "running" || conversation.state === "awaiting_input";
  const sandboxId = typeof conversation.metadata?.sandbox_id === "string" ? conversation.metadata.sandbox_id : null;
  const model = typeof conversation.metadata?.model === "string" ? conversation.metadata.model : null;

  return (
    <header className="conversation-header">
      <button type="button" className="icon-button sidebar-toggle" onClick={onOpenSidebar} aria-label="Open conversations">
        <Icon name="panel" />
      </button>
      <div className="header-main">
        <div className="header-title-row">
          <h2 title={conversation.title}>{conversation.title || "Untitled conversation"}</h2>
          <span className={classNames("connection-pill", `conn-${connection}`)} title={`SSE stream: ${connectionText(connection)}`}>
            <span className="dot" />
            {connectionText(connection)}
          </span>
        </div>
        <div className="header-meta">
          <code title={conversation.id}>{shortId(conversation.id, 16)}</code>
          <span className="meta-sep">·</span>
          <span title={conversation.working_dir}>{conversation.working_dir}</span>
          {sandboxId && (
            <>
              <span className="meta-sep">·</span>
              <span title={sandboxId}>sandbox {shortId(sandboxId, 12)}</span>
            </>
          )}
          {model && (
            <>
              <span className="meta-sep">·</span>
              <span title={`Conversation model override: ${model}`}>{model}</span>
            </>
          )}
        </div>
      </div>
      <div className="header-actions">
        <StateBadge state={conversation.state} spinning={connection === "connecting" && conversation.state === "running"} />
        {cancellable && (
          <button type="button" className="button danger-ghost" onClick={onCancel} disabled={busy} title="Record a durable cancellation">
            <Icon name="stop" size={13} />
            Cancel turn
          </button>
        )}
        <button
          type="button"
          className="button ghost"
          onClick={onRecover}
          disabled={busy}
          title="Claim running turns whose lease has expired"
        >
          <Icon name="activity" size={13} />
          Recover
        </button>
        <button type="button" className="icon-button" onClick={onRefresh} title="Reload conversation and events" aria-label="Refresh">
          <Icon name="refresh" />
        </button>
        <button
          type="button"
          className={classNames("icon-button", inspectorOpen && "is-active")}
          onClick={onToggleInspector}
          title="Toggle raw event inspector"
          aria-label="Toggle raw event inspector"
        >
          <Icon name="panel" />
        </button>
      </div>
    </header>
  );
}
