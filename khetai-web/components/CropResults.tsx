'use client'

import { Recommendation } from '@/app/page'

const CROP_EMOJI: Record<string, string> = {
  rice: '🌾', wheat: '🌿', maize: '🌽', cotton: '🌸', sugarcane: '🎋',
  jute: '🪴', coffee: '☕', coconut: '🥥', papaya: '🍈', orange: '🍊',
  apple: '🍎', muskmelon: '🍈', watermelon: '🍉', grapes: '🍇',
  mango: '🥭', banana: '🍌', pomegranate: '🍎', lentil: '🫘',
  blackgram: '🫘', mungbean: '🫘', mothbeans: '🫘', pigeonpeas: '🫘',
  kidneybeans: '🫘', chickpea: '🫘',
}

type Props = {
  recommendations: Recommendation[]
  topCrop: string
}

const MEDAL = ['🥇', '🥈', '🥉']

export default function CropResults({ recommendations, topCrop }: Props) {
  return (
    <div id="results" className="card">
      <h2 className="font-semibold text-gray-700 mb-1 flex items-center gap-2">
        <span>🏆</span> Crop Recommendations
      </h2>
      <p className="text-xs text-gray-400 mb-4">Based on your soil & climate data</p>

      {/* Top pick */}
      <div className="bg-gradient-to-r from-primary to-secondary rounded-2xl p-5 text-white text-center mb-4">
        <p className="text-sm opacity-80 mb-1">Best Crop for You</p>
        <div className="text-5xl mb-2">{CROP_EMOJI[topCrop.toLowerCase()] ?? '🌱'}</div>
        <p className="text-2xl font-bold capitalize">{topCrop}</p>
        <p className="text-sm opacity-80 mt-1">
          {recommendations[0]?.confidence_pct} confidence
        </p>
      </div>

      {/* All 3 */}
      <div className="space-y-3">
        {recommendations.map((rec, i) => (
          <div key={rec.crop} className="flex items-center gap-3">
            <span className="text-xl">{MEDAL[i] ?? `#${rec.rank}`}</span>
            <div className="flex-1">
              <div className="flex justify-between items-center mb-1">
                <span className="text-sm font-medium capitalize text-gray-700">
                  {CROP_EMOJI[rec.crop.toLowerCase()] ?? '🌱'} {rec.crop}
                </span>
                <span className="text-xs font-semibold text-primary">{rec.confidence_pct}</span>
              </div>
              <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-primary to-secondary rounded-full transition-all duration-700"
                  style={{ width: rec.confidence_pct }}
                />
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
