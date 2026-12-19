import React from 'react';
import { Loader2 } from 'lucide-react';

export default function NeuButton({
  children,
  variant = 'primary',
  icon: Icon = null,
  loading = false,
  disabled = false,
  type = 'button',
  onClick,
  className = '',
  ...rest
}) {
  const variantClass = variant === 'primary' ? 'neu-btn-primary' : 'neu-btn-secondary';

  return (
    <button
      type={type}
      disabled={disabled || loading}
      onClick={onClick}
      className={`neu-btn ${variantClass} ${className}`}
      {...rest}
    >
      {loading ? (
        <Loader2 size={16} className="spin" aria-hidden="true" />
      ) : (
        Icon && <Icon size={16} aria-hidden="true" />
      )}
      <span>{children}</span>
    </button>
  );
}
