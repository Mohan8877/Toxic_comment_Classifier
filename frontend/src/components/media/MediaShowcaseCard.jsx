import React, { useEffect, useRef, useState } from 'react';

function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReduced(mq.matches);
    const handler = (e) => setReduced(e.matches);
    mq.addEventListener?.('change', handler);
    return () => mq.removeEventListener?.('change', handler);
  }, []);

  return reduced;
}

/**
 * Editorial image/video showcase card with rich photography,
 * hover-triggered video playback, reduced-motion support, and graceful fallback.
 */
export function MediaShowcaseCard({
  imageSrc,
  imageAlt = '',
  videoSrc = null,
  autoPlayVideo = false,
  eyebrow,
  title,
  description,
  actionLabel,
  badge,
  variant = 'editorial',
  className = '',
  style = {},
  onClick,
  children,
}) {
  const videoRef = useRef(null);
  const reducedMotion = usePrefersReducedMotion();
  const [imgFailed, setImgFailed] = useState(false);
  const [videoFailed, setVideoFailed] = useState(false);
  const [hovered, setHovered] = useState(false);

  const handleMouseEnter = () => {
    setHovered(true);
    if (videoRef.current && videoSrc && !videoFailed && !reducedMotion && !autoPlayVideo) {
      videoRef.current.play().catch(() => {});
    }
  };

  const handleMouseLeave = () => {
    setHovered(false);
    if (videoRef.current && videoSrc && !autoPlayVideo) {
      videoRef.current.pause();
    }
  };

  const interactiveProps = onClick
    ? {
        role: 'button',
        tabIndex: 0,
        onClick,
        onKeyDown: (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onClick();
          }
        },
      }
    : {};

  return (
    <div
      className={`media-card media-card-${variant} ${onClick ? 'media-card-interactive' : ''} ${className}`}
      style={style}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      {...interactiveProps}
    >
      <div className="media-card-backdrop" aria-hidden="true">
        {!imgFailed && imageSrc && (
          <img
            src={imageSrc}
            alt={imageAlt}
            loading="lazy"
            decoding="async"
            className={`media-card-img ${hovered && !reducedMotion ? 'is-hovered' : ''}`}
            onError={() => setImgFailed(true)}
          />
        )}
        {videoSrc && !videoFailed && !reducedMotion && (
          <video
            ref={videoRef}
            src={videoSrc}
            poster={imageSrc}
            muted
            loop
            playsInline
            autoPlay={autoPlayVideo}
            preload={autoPlayVideo ? 'auto' : 'metadata'}
            className={`media-card-video ${autoPlayVideo || hovered ? 'is-visible' : ''}`}
            onError={() => setVideoFailed(true)}
          />
        )}
        <div className="media-card-scrim" />
        <div className="media-card-ambient" />
      </div>

      <div className="media-card-content">
        {(eyebrow || badge) && (
          <div className="media-card-meta">
            {eyebrow && <span className="media-card-eyebrow">{eyebrow}</span>}
            {badge && <span className="media-card-badge">{badge}</span>}
          </div>
        )}

        {title && <h2 className="media-card-title">{title}</h2>}
        {description && <p className="media-card-desc">{description}</p>}
        {children}

        {actionLabel && (
          <div className="media-card-action">
            <span>{actionLabel}</span>
          </div>
        )}
      </div>
    </div>
  );
}

/**
 * Compact ambient media banner for internal tool pages.
 */
export function PageHeroBanner({
  icon: Icon,
  eyebrow,
  title,
  subtitle,
  imageSrc,
  videoSrc = null,
  rightSlot = null,
}) {
  const reducedMotion = usePrefersReducedMotion();
  const [imgFailed, setImgFailed] = useState(false);
  const [videoFailed, setVideoFailed] = useState(false);

  return (
    <div className="page-hero-banner">
      <div className="page-hero-media" aria-hidden="true">
        {!imgFailed && imageSrc && (
          <img
            src={imageSrc}
            alt=""
            loading="eager"
            decoding="async"
            className="page-hero-img"
            onError={() => setImgFailed(true)}
          />
        )}
        {videoSrc && !videoFailed && !reducedMotion && (
          <video
            src={videoSrc}
            poster={imageSrc}
            muted
            loop
            playsInline
            autoPlay
            preload="metadata"
            className="page-hero-video"
            onError={() => setVideoFailed(true)}
          />
        )}
        <div className="page-hero-scrim" />
      </div>

      <div className="page-hero-inner">
        <div className="page-hero-copy">
          {eyebrow && <div className="page-hero-eyebrow">{eyebrow}</div>}
          <h1 className="page-title page-hero-title">
            {Icon && <Icon size={25} />} {title}
          </h1>
          {subtitle && <p className="page-subtitle page-hero-subtitle">{subtitle}</p>}
        </div>
        {rightSlot && <div className="page-hero-right">{rightSlot}</div>}
      </div>
    </div>
  );
}
