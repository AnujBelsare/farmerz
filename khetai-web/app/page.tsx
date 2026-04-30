'use client'

import { useState } from 'react'
import WeatherCard from '@/components/WeatherCard'
import SoilForm from '@/components/SoilForm'
import CropResults from '@/components/CropResults'
import DistrictSelector, { DistrictData } from '@/components/DistrictSelector'
import DataConfidenceBadge from '@/components/DataConfidenceBadge'

export type WeatherData = {
  city: string
  temp: number
  humidity: number
  description: string
  icon: string
}

export type Recommendation = {
  rank: number
  crop: string
  confidence: number
  confidence_pct: string
}

export default function Home() {
  const [weather, setWeather] = useState<WeatherData | null>(null)
  const [results, setResults] = useState<Recommendation[] | null>(null)
  const [topCrop, setTopCrop] = useState<string>('')
  // District data state — set when user selects a district (Requirements: 4.2, 5.1, 5.3)
  const [districtData, setDistrictData] = useState<DistrictData | null>(null)

  return (
    <main className="min-h-screen bg-gradient-to-b from-green-50 to-white">
      {/* Header */}
      <header className="bg-primary text-white px-5 py-4 flex items-center gap-3 sticky top-0 z-10 shadow-md">
        <span className="text-2xl">🌾</span>
        <div>
          <h1 className="text-lg font-bold leading-tight">KhetAI</h1>
          <p className="text-xs text-green-200">Smart Crop Recommendation</p>
        </div>
      </header>

      <div className="max-w-lg mx-auto px-4 py-6 space-y-5">
        {/* Weather Section */}
        <WeatherCard onWeatherLoad={setWeather} />

        {/* District Selector — above SoilForm (Requirement 5.1) */}
        <DistrictSelector
          onDistrictData={(data) => setDistrictData(data)}
        />

        {/* Data Confidence Badge — shown when district data is loaded (Requirement 4.2) */}
        {districtData && (
          <div className="px-1">
            <DataConfidenceBadge
              confidence={districtData.data_confidence}
              totalSamples={districtData.total_soil_samples}
            />
          </div>
        )}

        {/* Soil Form — receives district auto-fill data (Requirements: 5.3, 6.1) */}
        <SoilForm
          weather={weather}
          onResults={(recs, top) => {
            setResults(recs)
            setTopCrop(top)
          }}
          districtData={districtData ?? undefined}
        />

        {/* Results */}
        {results && <CropResults recommendations={results} topCrop={topCrop} />}
      </div>

      <footer className="text-center text-xs text-gray-400 py-6">
        KhetAI © {new Date().getFullYear()} · Built for Indian farmers
      </footer>
    </main>
  )
}
