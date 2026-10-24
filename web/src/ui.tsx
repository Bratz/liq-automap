import { AlertTriangle, CheckCircle, HelpCircle, Info, Loader2, XCircle } from "lucide-react";
import { useEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

// The few primitives every screen uses, with the variants of vam-portal's components/ui.

export const cn = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(" ");

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "accent" | "outline" | "ghost" | "danger";
  size?: "xs" | "sm" | "md";
  icon?: ReactNode;
  loading?: boolean;
};
const BUTTON = {
  primary: "bg-primary-900 text-white hover:bg-primary-800 active:bg-primary-950 dark:bg-neutral-50 dark:text-primary-900 dark:hover:bg-neutral-200",
  accent: "bg-accent-600 text-white hover:bg-accent-700 active:bg-accent-800",
  outline: "border border-edge-strong bg-surface-card text-primary-900 hover:border-primary-400 hover:bg-primary-50 dark:text-neutral-50 dark:hover:bg-primary-800/50",
  ghost: "text-primary-900 hover:bg-primary-50 dark:text-neutral-50 dark:hover:bg-primary-800/50",
  danger: "border border-error-300 bg-surface-card text-error-700 hover:bg-error-50 dark:border-error-500/40 dark:text-error-300 dark:hover:bg-error-500/10",
};
const BUTTON_SIZE = { xs: "h-7 px-2.5 text-caption gap-1", sm: "h-8 px-3 text-body-sm gap-1.5", md: "h-9 px-4 text-body-sm gap-2" };

export function Button({ variant = "outline", size = "md", icon, loading, className, children, disabled, type = "button", ...rest }: ButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      className={cn(
        "inline-flex select-none items-center justify-center whitespace-nowrap rounded-lg font-medium transition-colors duration-150",
        "disabled:cursor-not-allowed disabled:opacity-50",
        BUTTON[variant], BUTTON_SIZE[size], className,
      )}
      {...rest}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  );
}

export type Tone = "success" | "warning" | "error" | "info" | "neutral" | "accent";
const BADGE: Record<Tone, string> = {
  success: "bg-success-50 text-success-700 border-success-200/60 dark:bg-success-500/15 dark:text-success-300 dark:border-success-500/30",
  warning: "bg-warning-50 text-warning-700 border-warning-200/60 dark:bg-warning-500/15 dark:text-warning-300 dark:border-warning-500/30",
  error: "bg-error-50 text-error-700 border-error-200/60 dark:bg-error-500/15 dark:text-error-300 dark:border-error-500/30",
  info: "bg-accent-50 text-accent-700 border-accent-200/60 dark:bg-accent-500/15 dark:text-accent-300 dark:border-accent-500/30",
  accent: "bg-accent-50 text-accent-700 border-accent-200/60 dark:bg-accent-500/15 dark:text-accent-300 dark:border-accent-500/30",
  neutral: "bg-neutral-100 text-neutral-700 border-neutral-200/60 dark:bg-primary-800/60 dark:text-neutral-200 dark:border-primary-700/60",
};
const DOT: Record<Tone, string> = {
  success: "bg-success-500", warning: "bg-warning-500", error: "bg-error-500", info: "bg-accent-500", accent: "bg-accent-500", neutral: "bg-neutral-400",
};

/** A small status label. `dot` gives it a coloured dot instead of relying on the fill alone. */
export function Badge({ tone = "neutral", dot, className, children }: { tone?: Tone; dot?: boolean; className?: string; children: ReactNode }) {
  return (
    <span className={cn("inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-caption font-medium", BADGE[tone], className)}>
      {dot && <span className={cn("h-1.5 w-1.5 rounded-full", DOT[tone])} aria-hidden />}
      {children}
    </span>
  );
}

const ALERT_ICON = { success: CheckCircle, warning: AlertTriangle, error: XCircle, info: Info, accent: Info, neutral: Info };
const ALERT: Record<Tone, string> = {
  success: "border-success-200 bg-success-50 text-success-800 dark:border-success-500/30 dark:bg-success-500/10 dark:text-success-300",
  warning: "border-warning-200 bg-warning-50 text-warning-800 dark:border-warning-500/30 dark:bg-warning-500/10 dark:text-warning-300",
  error: "border-error-200 bg-error-50 text-error-800 dark:border-error-500/30 dark:bg-error-500/10 dark:text-error-300",
  info: "border-edge bg-surface-card text-neutral-700 dark:text-neutral-200",
  accent: "border-accent-200 bg-accent-50 text-accent-800 dark:border-accent-500/30 dark:bg-accent-500/10 dark:text-accent-300",
  neutral: "border-edge bg-surface-card text-neutral-700 dark:text-neutral-200",
};

/** A message with its icon. role defaults to "status"; pass "alert" for errors that must interrupt. */
export function Alert({ tone = "info", role = "status", className, children, action }: {
  tone?: Tone; role?: "status" | "alert" | "alertdialog"; className?: string; children: ReactNode; action?: ReactNode;
}) {
  const Icon = ALERT_ICON[tone];
  return (
    <div role={role} className={cn("flex items-start gap-2.5 rounded-lg border px-3 py-2.5 text-body-sm", ALERT[tone], className)}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1">{children}</div>
      {action}
    </div>
  );
}

/** A two-or-more-way switch: one option is always on. */
export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex rounded-lg bg-surface-muted p-0.5">
      {options.map((o) => (
        <button
          key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}
          className={cn(
            "inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-body-sm font-medium transition-colors",
            value === o.value ? "bg-surface-card text-primary-900 shadow-sm dark:text-neutral-50" : "text-neutral-500 hover:text-primary-900 dark:text-neutral-400 dark:hover:text-neutral-50",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A "?" that opens a short explanation. The detail lives here so the screen itself can stay terse. It closes on
 * Escape, on a click elsewhere, and when another one opens: open, it covered the fields beneath it (2026-10-23). */
export function Help({ label, children, align = "left" }: { label: string; children: ReactNode; align?: "left" | "right" }) {
  const ref = useRef<HTMLDetailsElement>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const me = ref.current;
    if (!open || !me) return;
    const shut = () => { me.open = false; };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") { shut(); me.querySelector("summary")?.focus(); } };
    const onPointer = (e: PointerEvent) => { if (!me.contains(e.target as Node)) shut(); };
    const onOther = (e: Event) => { if ((e as CustomEvent).detail !== me) shut(); };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer);
    window.addEventListener("help-open", onOther);
    window.dispatchEvent(new CustomEvent("help-open", { detail: me }));
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer);
      window.removeEventListener("help-open", onOther);
    };
  }, [open]);
  return (
    <details ref={ref} onToggle={(e) => setOpen(e.currentTarget.open)} className="group relative inline-block align-middle">
      <summary
        aria-label={label}
        className="flex h-5 w-5 cursor-pointer list-none items-center justify-center rounded-full text-neutral-400 hover:text-accent-700 dark:hover:text-accent-300 [&::-webkit-details-marker]:hidden"
      >
        <HelpCircle className="h-4 w-4" aria-hidden />
      </summary>
      <div
        className={cn(
          "absolute top-6 z-50 w-72 rounded-lg border border-edge bg-surface-card p-3 text-body-sm font-normal normal-case tracking-normal text-neutral-600 shadow-lg dark:text-neutral-300",
          align === "right" ? "right-0" : "left-0",
        )}
      >
        {children}
      </div>
    </details>
  );
}

export type ThemeMode = "system" | "light" | "dark";
/** Light, dark, or whatever the device says; remembered in this browser. Sets `dark` on <html>. */
export function useThemeMode(): [ThemeMode, (m: ThemeMode) => void] {
  const [mode, setMode] = useState<ThemeMode>(() => (localStorage.getItem("theme") as ThemeMode | null) ?? "system");
  useEffect(() => {
    const system = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => document.documentElement.classList.toggle("dark", mode === "dark" || (mode === "system" && system.matches));
    apply();
    localStorage.setItem("theme", mode);
    system.addEventListener("change", apply);
    return () => system.removeEventListener("change", apply);
  }, [mode]);
  return [mode, setMode];
}
