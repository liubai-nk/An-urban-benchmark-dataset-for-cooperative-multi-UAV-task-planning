import { type RefObject } from 'react';
import { Eye, EyeOff, Keyboard, X, type LucideIcon } from 'lucide-react';
import { Slider } from '@/components/ui/slider';

export function Measure({
  label,
  value,
  onChange,
  max,
  step = 1,
  unit = 'm',
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  max: number;
  step?: number;
  unit?: string;
}) {
  return (
    <div className="measure">
      <label>
        {label}
        <span className="numeric">
          <input
            type="number"
            min={0}
            max={unit === '%' ? 100 : undefined}
            step={step}
            value={value}
            aria-label={label + ' in ' + (unit === '%' ? 'percent' : 'meters')}
            onChange={(e) => {
              const n = Number(e.currentTarget.value);
              if (Number.isFinite(n) && n >= 0 && (unit !== '%' || n <= 100))
                onChange(n);
            }}
          />
          {unit}
        </span>
      </label>
      <Slider
        aria-label={label}
        value={[value]}
        min={0}
        max={Math.max(value, max)}
        step={step}
        onValueChange={(v) => onChange(Array.isArray(v) ? v[0] : Number(v))}
      />
    </div>
  );
}

export function Layer({
  name,
  visible,
  toggle,
  Icon,
  color,
  count,
}: {
  name: string;
  visible: boolean;
  toggle: (show: boolean) => void;
  Icon: LucideIcon;
  color: string;
  count?: number;
}) {
  return (
    <button
      className="layer"
      aria-pressed={visible}
      onClick={() => toggle(!visible)}
      title={visible ? 'Hide ' + name : 'Show ' + name}
    >
      <Icon style={{ color }} />
      {name}
      {count !== undefined && <small>{count.toLocaleString('en-US')}</small>}
      {visible ? <Eye /> : <EyeOff />}
    </button>
  );
}

export function Guide({
  dialog,
}: {
  dialog: RefObject<HTMLDialogElement | null>;
}) {
  return (
    <dialog ref={dialog} aria-labelledby="guide-heading">
      <article>
        <button
          className="icon close"
          aria-label="Close guide"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        <h2 id="guide-heading">
          <Keyboard />
          Editor guide
        </h2>
        <p>
          Import a city JSON, then import an optional corridor network. Files
          stay in this browser session. Export your work before leaving.
        </p>
        <dl>
          {[
            ['Select or drag a junction', 'V'],
            ['Pan the map', 'H'],
            ['Place junctions', 'J'],
            ['Connect two junctions', 'C'],
            ['Zoom around the pointer', 'Scroll'],
            ['Undo / redo', '⌘ or Ctrl + Z / ⇧ Z'],
            ['Remove selection', 'Delete'],
            ['Cancel drawing or selection', 'Esc'],
          ].map(([label, key]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>
                <kbd>{key}</kbd>
              </dd>
            </div>
          ))}
        </dl>
        <p>
          Click between endpoints to add waypoints. Undo removes the last
          waypoint. Right-drag to pan while drawing.
        </p>
        <p>
          Validate after editing. Red marks collisions and purple marks
          disconnected features. Export renumbers junctions in local meters.
        </p>
        <p>
          Obstacle checks include contact with either edge of the flight band,
          even when layers are hidden. Unknown tops have no upper bound. Missing
          bases use ground level.
        </p>
      </article>
    </dialog>
  );
}
