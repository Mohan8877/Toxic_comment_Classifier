import React from 'react';

export default function ClassifyWordmark({
  size = 'clamp(3rem, 7vw, 5.2rem)',
  animated = false,
}) {
  return (
    <span
      className={`classify-wordmark ${animated ? 'classify-wordmark-animated' : ''}`}
      style={{ fontSize: size }}
      aria-label="CLASSiFY"
    >
      <span className="classify-green">CLASSi</span>
      <span className="classify-red">FY</span>
    </span>
  );
}
