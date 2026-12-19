import React, { useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  PieChart,
  Pie,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';

const MONO_CATEGORY_STYLES = {
  toxic: { fill: 'rgba(255, 255, 255, 0.96)', stroke: '#FFFFFF' },
  severe_toxic: { fill: 'url(#monoHatchDense)', stroke: 'rgba(255, 255, 255, 0.85)' },
  obscene: { fill: 'rgba(255, 255, 255, 0.62)', stroke: 'rgba(255, 255, 255, 0.78)' },
  threat: { fill: 'url(#monoHatchLight)', stroke: 'rgba(255, 255, 255, 0.65)' },
  insult: { fill: 'rgba(255, 255, 255, 0.36)', stroke: 'rgba(255, 255, 255, 0.55)' },
  identity_hate: { fill: 'rgba(255, 255, 255, 0.2)', stroke: 'rgba(255, 255, 255, 0.45)' },
};

function MonochromeTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;
  const item = payload[0];
  const title = label || item.name || item.payload?.name || '';
  const value = item.value ?? 0;

  return (
    <div
      style={{
        backgroundColor: '#000000',
        border: '1px solid rgba(255, 255, 255, 0.28)',
        borderRadius: '10px',
        padding: '0.6rem 0.85rem',
        boxShadow: '0 14px 34px rgba(0, 0, 0, 0.9), 0 0 22px rgba(255, 255, 255, 0.08)',
        color: '#FFFFFF',
        minWidth: '124px',
      }}
    >
      {title && (
        <div
          style={{
            fontSize: '0.68rem',
            fontFamily: 'var(--font-mono)',
            textTransform: 'uppercase',
            letterSpacing: '0.1em',
            color: 'rgba(255, 255, 255, 0.65)',
            marginBottom: '0.2rem',
          }}
        >
          {title}
        </div>
      )}
      <div
        style={{
          fontSize: '1rem',
          fontWeight: 700,
          fontFamily: 'var(--font-mono)',
          color: '#FFFFFF',
          textShadow: '0 0 12px rgba(255, 255, 255, 0.28)',
        }}
      >
        {Number(value).toLocaleString()}
      </div>
    </div>
  );
}

function SharedSvgDefs() {
  return (
    <defs>
      <filter id="whiteLineGlow" x="-20%" y="-20%" width="140%" height="140%">
        <feGaussianBlur stdDeviation="3.2" result="blur" />
        <feMerge>
          <feMergeNode in="blur" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>

      <linearGradient id="monoAreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor="#FFFFFF" stopOpacity={0.28} />
        <stop offset="65%" stopColor="#FFFFFF" stopOpacity={0.06} />
        <stop offset="100%" stopColor="#FFFFFF" stopOpacity={0.0} />
      </linearGradient>

      <pattern id="monoHatchDense" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
        <rect width="6" height="6" fill="rgba(255,255,255,0.14)" />
        <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(255,255,255,0.72)" strokeWidth="2" />
      </pattern>

      <pattern id="monoHatchLight" width="8" height="8" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">
        <rect width="8" height="8" fill="rgba(255,255,255,0.08)" />
        <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(255,255,255,0.48)" strokeWidth="1.6" />
      </pattern>
    </defs>
  );
}

export function ToxicVsCleanChart({ toxic = 0, nonToxic = 0 }) {
  const data = [
    {
      name: '▲ Toxic',
      count: toxic,
      fill: 'rgba(239, 68, 68, 0.24)',
      stroke: 'rgba(239, 68, 68, 0.85)',
      glow: 'drop-shadow(0 0 10px rgba(239, 68, 68, 0.22))',
    },
    {
      name: '○ Non-Toxic',
      count: nonToxic,
      fill: 'rgba(34, 197, 94, 0.2)',
      stroke: 'rgba(34, 197, 94, 0.78)',
      glow: 'drop-shadow(0 0 10px rgba(34, 197, 94, 0.18))',
    },
  ];

  return (
    <ResponsiveContainer width="100%" height={248}>
      <BarChart data={data} margin={{ top: 14, right: 16, left: -12, bottom: 2 }}>
        <CartesianGrid vertical={false} stroke="rgba(255, 255, 255, 0.06)" strokeDasharray="3 4" />
        <XAxis
          dataKey="name"
          stroke="rgba(255, 255, 255, 0.55)"
          fontSize={11}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.72)', fontFamily: 'var(--font-mono)' }}
        />
        <YAxis
          stroke="rgba(255, 255, 255, 0.4)"
          fontSize={11}
          allowDecimals={false}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.45)', fontFamily: 'var(--font-mono)' }}
        />
        <Tooltip content={<MonochromeTooltip />} cursor={{ fill: 'rgba(255, 255, 255, 0.03)' }} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={68} animationDuration={500}>
          {data.map((entry) => (
            <Cell
              key={entry.name}
              fill={entry.fill}
              stroke={entry.stroke}
              strokeWidth={1.25}
              style={{ filter: entry.glow }}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ToxicDonutChart({ toxic = 0, nonToxic = 0 }) {
  const [activeIndex, setActiveIndex] = useState(null);
  const total = toxic + nonToxic;
  const toxicPct = total > 0 ? ((toxic / total) * 100).toFixed(1) : '0.0';

  const data =
    total > 0
      ? [
          {
            name: '▲ Toxic',
            value: toxic,
            fill: 'rgba(239, 68, 68, 0.34)',
            stroke: 'rgba(239, 68, 68, 0.9)',
            glow: 'drop-shadow(0 0 12px rgba(239, 68, 68, 0.28))',
          },
          {
            name: '○ Non-Toxic',
            value: nonToxic,
            fill: 'rgba(34, 197, 94, 0.22)',
            stroke: 'rgba(34, 197, 94, 0.78)',
            glow: 'drop-shadow(0 0 10px rgba(34, 197, 94, 0.2))',
          },
        ]
      : [{ name: 'No Data', value: 1, fill: 'rgba(255, 255, 255, 0.08)', stroke: 'rgba(255, 255, 255, 0.18)', glow: 'none' }];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
      <div style={{ position: 'relative', width: '100%', height: 224 }}>
        <ResponsiveContainer width="100%" height={224}>
          <PieChart>
            <SharedSvgDefs />
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={64}
              outerRadius={92}
              paddingAngle={total > 0 ? 4 : 0}
              onMouseEnter={(_, idx) => setActiveIndex(idx)}
              onMouseLeave={() => setActiveIndex(null)}
              animationDuration={550}
            >
              {data.map((entry, idx) => (
                <Cell
                  key={entry.name}
                  fill={entry.fill}
                  stroke={entry.stroke}
                  strokeWidth={activeIndex === idx ? 2 : 1.2}
                  style={{
                    filter: total > 0 ? entry.glow : 'none',
                    transition: 'filter 200ms ease',
                  }}
                />
              ))}
            </Pie>
            {total > 0 && <Tooltip content={<MonochromeTooltip />} />}
          </PieChart>
        </ResponsiveContainer>

        {/* Center Luminance Readout */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            pointerEvents: 'none',
          }}
        >
          <span
            style={{
              fontSize: '1.45rem',
              fontWeight: 800,
              fontFamily: 'var(--font-mono)',
              color: '#FFFFFF',
              textShadow: '0 0 20px rgba(255, 255, 255, 0.28)',
              lineHeight: 1.1,
            }}
          >
            {toxicPct}%
          </span>
          <span
            style={{
              fontSize: '0.62rem',
              fontFamily: 'var(--font-mono)',
              letterSpacing: '0.14em',
              textTransform: 'uppercase',
              color: 'rgba(255, 255, 255, 0.55)',
              marginTop: '0.2rem',
            }}
          >
            Toxic Share
          </span>
        </div>
      </div>

      {/* Minimal Ambient Legend */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '1.35rem',
          marginTop: '0.25rem',
          fontSize: '0.75rem',
          fontFamily: 'var(--font-mono)',
          color: 'rgba(255, 255, 255, 0.76)',
        }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: '2px',
              background: 'rgba(239, 68, 68, 0.45)',
              border: '1px solid rgba(239, 68, 68, 0.9)',
              boxShadow: '0 0 8px rgba(239, 68, 68, 0.35)',
            }}
          />
          ▲ Toxic ({toxic.toLocaleString()})
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: '2px',
              background: 'rgba(34, 197, 94, 0.28)',
              border: '1px solid rgba(34, 197, 94, 0.85)',
              boxShadow: '0 0 8px rgba(34, 197, 94, 0.28)',
            }}
          />
          ○ Non-Toxic ({nonToxic.toLocaleString()})
        </span>
      </div>
    </div>
  );
}

export function CategoryDistributionChart({ distribution = {} }) {
  const data = Object.entries(distribution).map(([key, val]) => {
    const style = MONO_CATEGORY_STYLES[key] || {
      fill: 'rgba(255, 255, 255, 0.5)',
      stroke: 'rgba(255, 255, 255, 0.75)',
    };
    return {
      rawKey: key,
      name: key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
      count: Number(val || 0),
      fill: style.fill,
      stroke: style.stroke,
    };
  });

  return (
    <ResponsiveContainer width="100%" height={248}>
      <BarChart data={data} margin={{ top: 14, right: 16, left: -12, bottom: 12 }}>
        <SharedSvgDefs />
        <CartesianGrid vertical={false} stroke="rgba(255, 255, 255, 0.06)" strokeDasharray="3 4" />
        <XAxis
          dataKey="name"
          stroke="rgba(255, 255, 255, 0.55)"
          fontSize={10.5}
          interval={0}
          angle={-14}
          textAnchor="end"
          height={48}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.72)', fontFamily: 'var(--font-mono)' }}
        />
        <YAxis
          stroke="rgba(255, 255, 255, 0.4)"
          fontSize={11}
          allowDecimals={false}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.45)', fontFamily: 'var(--font-mono)' }}
        />
        <Tooltip content={<MonochromeTooltip />} cursor={{ fill: 'rgba(255, 255, 255, 0.03)' }} />
        <Bar dataKey="count" radius={[5, 5, 0, 0]} maxBarSize={44} animationDuration={550}>
          {data.map((entry) => (
            <Cell key={entry.rawKey} fill={entry.fill} stroke={entry.stroke} strokeWidth={1} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function SeverityDistributionChart({ comments = [] }) {
  const buckets = { Allow: 0, Flag: 0, 'Hide & Flag': 0 };
  for (const c of comments) {
    if (c.error || c.toxicity_score == null || (c.status && c.status !== 'classified')) continue;
    const s = Number(c.toxicity_score);
    if (s < 0.3) buckets.Allow += 1;
    else if (s < 0.75) buckets.Flag += 1;
    else buckets['Hide & Flag'] += 1;
  }
  const data = [
    {
      name: '○ Allow (<0.30)',
      count: buckets.Allow,
      fill: 'rgba(34, 197, 94, 0.18)',
      stroke: 'rgba(34, 197, 94, 0.72)',
      glow: 'drop-shadow(0 0 8px rgba(34, 197, 94, 0.16))',
    },
    {
      name: '◈ Flag (0.30–0.74)',
      count: buckets.Flag,
      fill: 'rgba(255, 255, 255, 0.28)',
      stroke: 'rgba(255, 255, 255, 0.78)',
      glow: 'drop-shadow(0 0 8px rgba(255, 255, 255, 0.16))',
    },
    {
      name: '▲ Hide & Flag (≥0.75)',
      count: buckets['Hide & Flag'],
      fill: 'rgba(239, 68, 68, 0.26)',
      stroke: 'rgba(239, 68, 68, 0.86)',
      glow: 'drop-shadow(0 0 10px rgba(239, 68, 68, 0.22))',
    },
  ];

  return (
    <ResponsiveContainer width="100%" height={248}>
      <BarChart data={data} margin={{ top: 14, right: 16, left: -12, bottom: 2 }}>
        <CartesianGrid vertical={false} stroke="rgba(255, 255, 255, 0.06)" strokeDasharray="3 4" />
        <XAxis
          dataKey="name"
          stroke="rgba(255, 255, 255, 0.55)"
          fontSize={10.5}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.72)', fontFamily: 'var(--font-mono)' }}
        />
        <YAxis
          stroke="rgba(255, 255, 255, 0.4)"
          fontSize={11}
          allowDecimals={false}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.45)', fontFamily: 'var(--font-mono)' }}
        />
        <Tooltip content={<MonochromeTooltip />} cursor={{ fill: 'rgba(255, 255, 255, 0.03)' }} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={56} animationDuration={500}>
          {data.map((entry) => (
            <Cell
              key={entry.name}
              fill={entry.fill}
              stroke={entry.stroke}
              strokeWidth={1.2}
              style={{ filter: entry.glow }}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ActivityAreaChart({ activityByDay = {} }) {
  const data = Object.entries(activityByDay).map(([day, count]) => ({
    day,
    count: Number(count || 0),
  }));

  if (!data.length) {
    return (
      <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', paddingTop: '1rem' }}>
        Activity time-series will appear after classifications are recorded.
      </p>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={248}>
      <AreaChart data={data} margin={{ top: 14, right: 16, left: -12, bottom: 2 }}>
        <SharedSvgDefs />
        <CartesianGrid vertical={false} stroke="rgba(255, 255, 255, 0.06)" strokeDasharray="3 4" />
        <XAxis
          dataKey="day"
          stroke="rgba(255, 255, 255, 0.45)"
          fontSize={10.5}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.6)', fontFamily: 'var(--font-mono)' }}
        />
        <YAxis
          stroke="rgba(255, 255, 255, 0.4)"
          fontSize={11}
          allowDecimals={false}
          axisLine={false}
          tickLine={false}
          tick={{ fill: 'rgba(255, 255, 255, 0.45)', fontFamily: 'var(--font-mono)' }}
        />
        <Tooltip content={<MonochromeTooltip />} cursor={{ stroke: 'rgba(255, 255, 255, 0.25)', strokeDasharray: '3 3' }} />
        <Area
          type="monotone"
          dataKey="count"
          stroke="#FFFFFF"
          strokeWidth={2.2}
          fill="url(#monoAreaGrad)"
          filter="url(#whiteLineGlow)"
          dot={{ r: 3, fill: '#000000', stroke: '#FFFFFF', strokeWidth: 1.6 }}
          activeDot={{ r: 5.5, fill: '#FFFFFF', stroke: 'rgba(255, 255, 255, 0.4)', strokeWidth: 4 }}
          animationDuration={650}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
