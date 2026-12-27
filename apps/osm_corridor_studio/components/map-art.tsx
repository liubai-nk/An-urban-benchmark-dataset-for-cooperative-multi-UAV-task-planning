// A schematic map key for the empty workspace, using the editor's layer colors.
const stops = [
  [53, 125],
  [106, 106],
  [126, 64],
  [203, 64],
  [252, 102],
  [299, 70],
];
export function MapArt() {
  return (
    <svg
      className="map-art"
      viewBox="0 0 350 188"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <clipPath id="survey-area">
          <rect x="16" y="14" width="318" height="160" />
        </clipPath>
        <pattern
          id="blocks"
          width="58"
          height="50"
          patternUnits="userSpaceOnUse"
        >
          <path fill="#edf1f4" d="M2 2h54v46H2z" />
          <path
            fill="var(--building)"
            d="M6 6h11v15H6zM20 6h10v9H20zM37 6h15v20h-6V13h-9zM6 26h16v5h-9v12H6zM26 25h13v18H26zM42 33h10v10H42z"
          />
        </pattern>
      </defs>
      <g clipPath="url(#survey-area)">
        <path fill="#fff" d="M16 14H334V174H16z" />
        <path
          transform="rotate(-20 105 106)"
          fill="url(#blocks)"
          d="M-55 -35H220V270H-55z"
        />
        <path
          fill="url(#blocks)"
          d="M91 9H342V168L195 157 119 152 106 106 126 64Z"
        />
        <path
          fill="#e2e9ed"
          d="M178 71H227V97H178zM122 115H165V145H122zM35 32L68 20 75 41 42 53Z"
        />
        <path
          transform="rotate(12 265 136)"
          fill="url(#blocks)"
          d="M181 100H370V211H181z"
        />
        <path
          stroke="#fff"
          strokeWidth="6"
          d="M16 138L106 106 126 64H336M126 64L88 4M106 106L135 194M185 10V184M106 106H175L335 140M244 106L337 44"
        />
        <path
          d="M218 -6C217 21 258 45 237 75S143 111 161 188"
          stroke="#fff"
          strokeWidth="32"
        />
        <path
          d="M218 -6C217 21 258 45 237 75S143 111 161 188"
          stroke="var(--water)"
          strokeWidth="24"
        />
        <path
          d="M218 -6C217 21 258 45 237 75S143 111 161 188"
          stroke="#94c4d5"
          strokeWidth="1"
          strokeDasharray="7 5"
        />
        <path
          stroke="#fff"
          strokeWidth="6"
          d="M136 139H180M198 16H250M201 63L252 102"
        />
        <path
          stroke="var(--road)"
          strokeWidth=".8"
          d="M136 139H180M198 16H250"
        />
        <g strokeLinejoin="round" strokeLinecap="round">
          <polyline points={stops.join(' ')} stroke="white" strokeWidth="5" />
          <polyline
            points={stops.join(' ')}
            stroke="var(--corridor)"
            strokeWidth="3.2"
          />
          {stops.map(([x, y], index) => (
            <circle
              key={x}
              cx={x}
              cy={y}
              r={index === 0 || index === stops.length - 1 ? 6 : 4.5}
              fill="var(--junction)"
              stroke="white"
              strokeWidth="1.4"
            />
          ))}
        </g>
      </g>
      <rect
        x="16"
        y="14"
        width="318"
        height="160"
        stroke="var(--building-outline)"
        strokeWidth=".8"
      />
      <path
        stroke="var(--soft)"
        strokeWidth="1.25"
        d="M9 14H23M16 7V21M327 14H341M334 7V21M9 174H23M16 167V181M327 174H341M334 167V181"
      />
    </svg>
  );
}
