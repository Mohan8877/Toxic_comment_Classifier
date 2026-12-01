import React from 'react';
import { AlertTriangle } from 'lucide-react';

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || 'Unexpected rendering error.' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="neu-card" style={{ margin: '2rem auto', maxWidth: 600 }}>
          <div className="alert-box error">
            <AlertTriangle size={20} />
            <div>
              <strong>Interface Error</strong>
              <p style={{ marginTop: '0.25rem' }}>{this.state.message}</p>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
