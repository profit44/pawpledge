/** Illustrated pet badge (SVG) - we never ship starter-dataset photos. */
export default function PetBadge({ species, seed = 0, size = 64 }: { species: string; seed?: number; size?: number }) {
  const cat = species === "Cat";
  const palettes = [
    ["#FDE7C7", "#D97706"], ["#D9F2EE", "#0F766E"], ["#FBE0DC", "#E11D48"], ["#E7E3FA", "#6D28D9"], ["#E6EFE0", "#4D7C0F"],
  ];
  const [bg, fg] = palettes[seed % palettes.length];
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" role="img" aria-label={cat ? "Illustrated cat badge" : "Illustrated dog badge"} className="pet-badge">
      <rect width="64" height="64" rx="16" fill={bg} />
      {cat ? (
        <g fill={fg}>
          <path d="M17 30 L19 14 L30 24 Z" />
          <path d="M47 30 L45 14 L34 24 Z" />
          <ellipse cx="32" cy="37" rx="16" ry="14" />
        </g>
      ) : (
        <g fill={fg}>
          <ellipse cx="16" cy="30" rx="6" ry="11" transform="rotate(15 16 30)" />
          <ellipse cx="48" cy="30" rx="6" ry="11" transform="rotate(-15 48 30)" />
          <ellipse cx="32" cy="36" rx="15" ry="14" />
        </g>
      )}
      <circle cx="26" cy="35" r="2.2" fill="#fff" />
      <circle cx="38" cy="35" r="2.2" fill="#fff" />
      <ellipse cx="32" cy="42" rx="3" ry="2.2" fill="#fff" />
      <path d="M29 45 Q32 48 35 45" stroke="#fff" strokeWidth="1.5" fill="none" strokeLinecap="round" />
    </svg>
  );
}
