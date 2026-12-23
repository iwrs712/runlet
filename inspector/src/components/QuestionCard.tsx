import { useEffect, useState } from "react";
import type { AskOption, FieldPrompt, QuestionData, QuestionPrompt, RunletEvent } from "../types";
import { classNames, timeOfDay } from "../format";
import { Icon } from "./Icon";

interface QuestionCardProps {
  event: RunletEvent;
  active: boolean;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
  onAnswer: (text: string, input?: Record<string, unknown>) => Promise<boolean>;
}

type AnswerMap = Record<string, unknown>;

function optionOf(option: string | AskOption): AskOption {
  return typeof option === "string" ? { label: option } : option;
}

function fieldType(raw: string | undefined): string {
  const value = String(raw || "str").toLowerCase();
  if (value === "string" || value === "text") return "str";
  if (value === "integer") return "int";
  if (value === "number") return "float";
  if (value === "boolean") return "bool";
  if (value === "array") return "list";
  if (value === "object") return "dict";
  return value;
}

function promptsOf(data: QuestionData): { questions: QuestionPrompt[]; fields: FieldPrompt[] } {
  let questions: QuestionPrompt[] = Array.isArray(data.questions)
    ? data.questions.filter((item) => item && typeof item.question === "string")
    : [];
  if (questions.length === 0 && typeof data.question === "string") {
    questions = [
      {
        question: data.question,
        options: Array.isArray(data.options) ? data.options : undefined,
        multi_select: Boolean(data.multi_select),
        allow_custom: data.allow_custom !== false,
        required: true,
      },
    ];
  }
  const fields: FieldPrompt[] = Array.isArray(data.fields)
    ? data.fields.filter((item) => item && typeof item.name === "string")
    : [];
  return { questions, fields };
}

function questionKey(question: QuestionPrompt, index: number, total: number): string {
  if (question.key) return question.key;
  if (question.header) return question.header;
  return total === 1 ? "answer" : `q${index + 1}`;
}

function isMissing(value: unknown): boolean {
  if (value === undefined || value === null) return true;
  if (typeof value === "string") return value.trim().length === 0;
  if (Array.isArray(value)) return value.length === 0;
  return false;
}

function initialAnswers(data: QuestionData): AnswerMap {
  const { questions, fields } = promptsOf(data);
  const total = questions.length + fields.length;
  const initial: AnswerMap = {};
  questions.forEach((question, index) => {
    initial[questionKey(question, index, total)] = question.multi_select ? [] : "";
  });
  fields.forEach((field) => {
    if (field.default !== undefined) {
      initial[field.name] = field.default;
    } else {
      const type = fieldType(field.type);
      initial[field.name] = type === "bool" ? false : type === "list" ? [] : type === "dict" ? {} : "";
    }
  });
  return initial;
}

function displayValue(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function prepareFieldValue(field: FieldPrompt, value: unknown): unknown {
  const type = fieldType(field.type);
  if (type === "bool") return Boolean(value);
  if (type === "int") {
    if (typeof value === "number") return Math.trunc(value);
    const text = String(value ?? "").trim();
    return /^[+-]?\d+$/.test(text) ? Number(text) : text;
  }
  if (type === "float") {
    if (typeof value === "number") return value;
    const text = String(value ?? "").trim();
    const parsed = Number(text);
    return text !== "" && Number.isFinite(parsed) ? parsed : text;
  }
  if (type === "list" || type === "dict") {
    if (typeof value !== "string") return value;
    try {
      return JSON.parse(value);
    } catch {
      return value;
    }
  }
  return value === undefined || value === null ? "" : typeof value === "string" ? value : displayValue(value);
}

export function QuestionCard({ event, active, selected, onSelect, onAnswer }: QuestionCardProps) {
  const data = event.data as QuestionData;
  const isApproval = data.kind === "approval";
  const [answers, setAnswers] = useState<AnswerMap>({});
  const [sending, setSending] = useState(false);
  const [validation, setValidation] = useState<string | null>(null);

  useEffect(() => {
    if (!isApproval) setAnswers(initialAnswers(data));
    setValidation(null);
    setSending(false);
  }, [event.seq, active, isApproval, data]);

  const submit = async (text: string, input?: Record<string, unknown>) => {
    if (!active || sending) return;
    setSending(true);
    try {
      const ok = await onAnswer(text, input);
      if (ok) setValidation(null);
    } finally {
      setSending(false);
    }
  };

  if (isApproval) {
    const toolName = String(data.tool_name ?? "tool");
    const note = String(data.note ?? `Approve running tool ${toolName}?`);
    const approveLabel = String(data.approve_label ?? "Approve");
    const rejectLabel = String(data.reject_label ?? "Reject");
    return (
      <div
        className={classNames("event-card question-card approval-card", selected && "is-selected", active && "is-active")}
        onClick={() => onSelect(event)}
      >
        <div className="question-head">
          <span className="question-icon">
            <Icon name="alert" size={14} />
          </span>
          <span className="question-title">Approval required</span>
          <span className="tag tag-warn">{toolName}</span>
          {active ? <span className="tag tag-warn">awaiting decision</span> : <span className="tag tag-muted">inactive</span>}
          {event.at && <span className="question-time">{timeOfDay(event.at)}</span>}
        </div>
        <div className="approval-note">{note}</div>
        {data.arguments !== undefined && (
          <div className="code-section approval-args" onClick={(clickEvent) => clickEvent.stopPropagation()}>
            <div className="code-label">arguments</div>
            <pre className="code-block">{JSON.stringify(data.arguments, null, 2)}</pre>
          </div>
        )}
        {active ? (
          <div className="approval-actions" onClick={(clickEvent) => clickEvent.stopPropagation()}>
            <button
              type="button"
              className="button primary"
              disabled={sending}
              onClick={() => void submit(approveLabel, { answers: { approved: true } })}
            >
              <Icon name="check" size={13} />
              {approveLabel}
            </button>
            <button
              type="button"
              className="button danger-ghost"
              disabled={sending}
              onClick={() => void submit(rejectLabel, { answers: { approved: false } })}
            >
              <Icon name="x" size={13} />
              {rejectLabel}
            </button>
          </div>
        ) : (
          <div className="question-inactive-note">
            This approval request is no longer active (already decided, cancelled, or moved on).
          </div>
        )}
      </div>
    );
  }

  const { questions, fields } = promptsOf(data);
  const total = questions.length + fields.length;

  const submitForm = async () => {
    const missing: string[] = [];
    const payload: AnswerMap = {};
    questions.forEach((question, index) => {
      const key = questionKey(question, index, total);
      const value = answers[key];
      if (question.required !== false && isMissing(value)) missing.push(question.question);
      payload[key] = value;
    });
    fields.forEach((field) => {
      const value = prepareFieldValue(field, answers[field.name]);
      if (field.required !== false && isMissing(value)) missing.push(field.name);
      payload[field.name] = value;
    });
    if (missing.length > 0) {
      setValidation(`Required: ${missing.join(", ")}`);
      return;
    }
    const summary = Object.entries(payload)
      .map(([key, value]) => `${key}: ${typeof value === "string" ? value : JSON.stringify(value)}`)
      .join("\n");
    await submit(summary, { answers: payload });
  };

  return (
    <div
      className={classNames("event-card question-card", selected && "is-selected", active && "is-active")}
      onClick={() => onSelect(event)}
    >
      <div className="question-head">
        <span className="question-icon">
          <Icon name="help" size={14} />
        </span>
        <span className="question-title">{fields.length > 0 && questions.length === 0 ? "Input requested" : "Question"}</span>
        <span className="tag">{String(data.kind ?? "ask_user")}</span>
        {active ? <span className="tag tag-warn">awaiting answer</span> : <span className="tag tag-muted">inactive</span>}
        {event.at && <span className="question-time">{timeOfDay(event.at)}</span>}
      </div>

      <div className="question-list" onClick={(clickEvent) => clickEvent.stopPropagation()}>
        {total === 0 && <div className="muted">(question payload has no prompts)</div>}
        {questions.map((question, index) => {
          const key = questionKey(question, index, total);
          const options = (question.options ?? []).map(optionOf);
          const multi = Boolean(question.multi_select);
          const allowCustom = question.allow_custom !== false;
          const value = answers[key];
          return (
            <div className="prompt-block" key={key}>
              <div className="prompt-label">
                {question.header && <span className="prompt-header">{question.header}</span>}
                <span className="question-text">{question.question}</span>
                {question.required !== false && <span className="required-mark">*</span>}
              </div>
              {options.length > 0 && (
                <div className="option-row">
                  {options.map((option) => {
                    const picked = multi
                      ? Array.isArray(value) && value.includes(option.label)
                      : value === option.label;
                    return (
                      <button
                        key={option.label}
                        type="button"
                        className={classNames("option-chip", picked && "is-picked")}
                        title={option.description}
                        disabled={!active || sending}
                        onClick={() => {
                          setAnswers((current) => {
                            if (multi) {
                              const list = Array.isArray(current[key]) ? (current[key] as string[]) : [];
                              const next = picked ? list.filter((item) => item !== option.label) : [...list, option.label];
                              return { ...current, [key]: next };
                            }
                            return { ...current, [key]: option.label };
                          });
                        }}
                      >
                        {option.label}
                      </button>
                    );
                  })}
                </div>
              )}
              {(options.length === 0 || allowCustom) && !multi && (
                <textarea
                  value={typeof value === "string" ? value : displayValue(value)}
                  onChange={(inputEvent) => setAnswers((current) => ({ ...current, [key]: inputEvent.target.value }))}
                  placeholder={options.length > 0 ? "Or type a custom answer…" : "Type your answer…"}
                  rows={2}
                  disabled={!active || sending}
                />
              )}
            </div>
          );
        })}

        {fields.map((field) => {
          const type = fieldType(field.type);
          const value = answers[field.name];
          const options = field.options ?? [];
          return (
            <div className="prompt-block" key={field.name}>
              <div className="prompt-label">
                <span className="prompt-header mono">{field.name}</span>
                {field.description && <span className="field-description">{field.description}</span>}
                <span className="field-type">{type}</span>
                {field.required !== false && <span className="required-mark">*</span>}
              </div>
              {type === "bool" ? (
                <label className="checkbox-row" onClick={(clickEvent) => clickEvent.stopPropagation()}>
                  <input
                    type="checkbox"
                    checked={Boolean(value)}
                    onChange={(inputEvent) =>
                      setAnswers((current) => ({ ...current, [field.name]: inputEvent.target.checked }))
                    }
                    disabled={!active || sending}
                  />
                  <span>{value ? "Yes" : "No"}</span>
                </label>
              ) : options.length > 0 ? (
                <div className="option-row">
                  {options.map((option) => (
                    <button
                      key={option}
                      type="button"
                      className={classNames("option-chip", value === option && "is-picked")}
                      disabled={!active || sending}
                      onClick={() => setAnswers((current) => ({ ...current, [field.name]: option }))}
                    >
                      {option}
                    </button>
                  ))}
                </div>
              ) : type === "int" || type === "float" ? (
                <input
                  className="text-input"
                  type="number"
                  step={type === "int" ? "1" : "any"}
                  value={value === undefined || value === null ? "" : String(value)}
                  onChange={(inputEvent) =>
                    setAnswers((current) => ({ ...current, [field.name]: inputEvent.target.value }))
                  }
                  disabled={!active || sending}
                />
              ) : type === "list" || type === "dict" ? (
                <textarea
                  value={displayValue(value)}
                  onChange={(inputEvent) =>
                    setAnswers((current) => ({ ...current, [field.name]: inputEvent.target.value }))
                  }
                  placeholder={type === "list" ? '["a", "b"]' : '{"key": "value"}'}
                  rows={2}
                  disabled={!active || sending}
                />
              ) : (
                <textarea
                  value={displayValue(value)}
                  onChange={(inputEvent) =>
                    setAnswers((current) => ({ ...current, [field.name]: inputEvent.target.value }))
                  }
                  placeholder={field.description || "Type a value…"}
                  rows={2}
                  disabled={!active || sending}
                />
              )}
            </div>
          );
        })}
      </div>

      {active ? (
        <div className="question-submit" onClick={(clickEvent) => clickEvent.stopPropagation()}>
          {validation && <div className="validation-note">{validation}</div>}
          <button type="button" className="button primary" onClick={() => void submitForm()} disabled={sending}>
            <Icon name="send" size={13} />
            {sending ? "Sending…" : "Answer & resume"}
          </button>
        </div>
      ) : (
        <div className="question-inactive-note">
          This question is no longer active (the turn was answered, cancelled, or moved on).
        </div>
      )}
    </div>
  );
}
