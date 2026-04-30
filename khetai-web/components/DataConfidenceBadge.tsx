/**
 * DataConfidenceBadge — displays the reliability of auto-filled soil data.
 * Requirements: 4.2, 4.3, 4.4, 4.5
 */

type Confidence = 'low' | 'medium' | 'high' | 'very_high'

type Props = {
  confidence: Confidence
  totalSamples: number
}

const LABELS: Record<Confidence, string> = {
  low: 'Low Confidence',
  medium: 'Medium Confidence',
  high: 'High Confidence',
  very_high: 'Very High Confidence',
}

export default function DataConfidenceBadge({ confidence, totalSamples }: Props) {
  // Requirement 4.4 — amber/yellow for "low"; Requirement 4.5 — green/blue for others
  const isLow = confidence === 'low'
  const badgeClasses = isLow
    ? 'bg-amber-100 text-amber-700 border border-amber-300'
    : 'bg-green-100 text-green-700 border border-green-300'

  const iconClasses = isLow ? 'text-amber-500' : 'text-green-500'

  return (
    <div className="flex items-center gap-2">
      {/* Badge with tooltip showing raw sample count (Requirement 4.3) */}
      <span
        className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold ${badgeClasses}`}
        title={`${totalSamples.toLocaleString()} soil samples`}
      >
        <span className={iconClasses}>{isLow ? '⚠️' : '✓'}</span>
        {LABELS[confidence]}
      </span>
      {/* Sub-label showing raw sample count (Requirement 4.3) */}
      <span className="text-xs text-gray-400">
        {totalSamples.toLocaleString()} samples
      </span>
    </div>
  )
}
