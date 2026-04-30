'use client'

import { useState, useEffect } from 'react'

export type DistrictData = {
  nitrogen: number
  phosphorus: number
  potassium: number
  ph: number
  data_confidence: 'low' | 'medium' | 'high' | 'very_high'
  total_soil_samples: number
  temperature?: number
  humidity?: number
  rainfall?: number
  rainfall_source?: string
  weather_error?: string
}

type District = {
  district_code: number
  district_name: string
  state_name: string
}

type Props = {
  onDistrictData: (data: DistrictData) => void
  onLoading?: (loading: boolean) => void
}

export default function DistrictSelector({ onDistrictData, onLoading }: Props) {
  const [states, setStates] = useState<string[]>([])
  const [statesLoading, setStatesLoading] = useState(true)
  const [statesError, setStatesError] = useState('')

  const [selectedState, setSelectedState] = useState('')
  const [districts, setDistricts] = useState<District[]>([])
  const [districtsLoading, setDistrictsLoading] = useState(false)

  const [selectedDistrict, setSelectedDistrict] = useState<District | null>(null)
  const [dataLoading, setDataLoading] = useState(false)
  const [error, setError] = useState('')

  // Fetch states on mount (Requirement 5.1)
  useEffect(() => {
    async function loadStates() {
      setStatesLoading(true)
      setStatesError('')
      try {
        const res = await fetch('/api/states')
        if (!res.ok) throw new Error('Failed to load states')
        const data = await res.json()
        setStates(data.states ?? [])
      } catch (e: any) {
        setStatesError(e.message || 'Failed to load states')
      } finally {
        setStatesLoading(false)
      }
    }
    loadStates()
  }, [])

  // Fetch districts when state changes (Requirement 5.2)
  async function handleStateChange(state: string) {
    setSelectedState(state)
    setSelectedDistrict(null)
    setDistricts([])
    setError('')

    if (!state) return

    setDistrictsLoading(true)
    try {
      const res = await fetch(`/api/districts?state=${encodeURIComponent(state)}`)
      if (!res.ok) throw new Error('Failed to load districts')
      const data = await res.json()
      setDistricts(data.districts ?? [])
    } catch (e: any) {
      setError(e.message || 'Failed to load districts')
    } finally {
      setDistrictsLoading(false)
    }
  }

  // Handle district selection — attempt geolocation, then fetch district data
  // Requirements: 5.3, 5.4, 5.5, 5.7, 5.8
  async function handleDistrictChange(districtCode: string) {
    const district = districts.find(d => String(d.district_code) === districtCode) ?? null
    setSelectedDistrict(district)
    setError('')

    if (!district) return

    setDataLoading(true)
    onLoading?.(true)

    try {
      // Attempt geolocation (Requirement 5.4)
      let lat: number | null = null
      let lon: number | null = null

      if (typeof navigator !== 'undefined' && navigator.geolocation) {
        try {
          const position = await new Promise<GeolocationPosition>((resolve, reject) => {
            navigator.geolocation.getCurrentPosition(resolve, reject, {
              timeout: 5000,
              maximumAge: 60000,
            })
          })
          lat = position.coords.latitude
          lon = position.coords.longitude
        } catch {
          // Geolocation denied or unavailable — proceed without lat/lon (Requirement 5.5)
        }
      }

      const params = new URLSearchParams()
      if (lat !== null && lon !== null) {
        params.set('lat', String(lat))
        params.set('lon', String(lon))
      }

      const query = params.toString()
      const url = `/api/district-data/${district.district_code}${query ? `?${query}` : ''}`

      const res = await fetch(url)
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || `Request failed with status ${res.status}`)
      }

      const data: DistrictData = await res.json()
      onDistrictData(data)
    } catch (e: any) {
      // Requirement 5.8 — show inline error, leave SoilForm unchanged
      setError(e.message || 'Failed to fetch district data')
    } finally {
      setDataLoading(false)
      onLoading?.(false)
    }
  }

  return (
    <div className="card">
      <h2 className="font-semibold text-gray-700 mb-4 flex items-center gap-2">
        <span>📍</span> Select Your Location
      </h2>

      <div className="space-y-3">
        {/* State dropdown */}
        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            State
          </label>
          {statesError ? (
            <div className="bg-red-50 border border-red-200 rounded-xl px-4 py-2.5 text-xs text-red-600">
              {statesError}
            </div>
          ) : (
            <select
              className="input-field"
              value={selectedState}
              onChange={e => handleStateChange(e.target.value)}
              disabled={statesLoading}
            >
              {statesLoading ? (
                <option value="">Loading...</option>
              ) : (
                <>
                  <option value="">— Select a state —</option>
                  {states.map(s => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </>
              )}
            </select>
          )}
        </div>

        {/* District dropdown — shows loading spinner while fetching (Requirement 5.6) */}
        <div>
          <label className="block text-xs font-medium text-gray-600 mb-1">
            District
          </label>
          <select
            className="input-field"
            value={selectedDistrict ? String(selectedDistrict.district_code) : ''}
            onChange={e => handleDistrictChange(e.target.value)}
            disabled={!selectedState || districtsLoading || dataLoading}
          >
            {districtsLoading ? (
              <option value="">Loading...</option>
            ) : (
              <>
                <option value="">
                  {selectedState ? '— Select a district —' : '— Select a state first —'}
                </option>
                {districts.map(d => (
                  <option key={d.district_code} value={String(d.district_code)}>
                    {d.district_name}
                  </option>
                ))}
              </>
            )}
          </select>
        </div>

        {/* Loading indicator while fetching district data (Requirement 5.7) */}
        {dataLoading && (
          <div className="flex items-center gap-2 text-xs text-gray-500 px-1">
            <svg className="animate-spin h-4 w-4 text-primary" viewBox="0 0 24 24" fill="none">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z" />
            </svg>
            Fetching soil data for your district...
          </div>
        )}

        {/* Inline error (Requirement 5.8) */}
        {error && (
          <div className="bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-xs text-red-600">
            {error}
          </div>
        )}
      </div>
    </div>
  )
}
