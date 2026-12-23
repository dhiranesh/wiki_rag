import React, { useEffect } from 'react';
import { CloseIcon } from './Icons.jsx';

export default function ImageModal({ image, onClose }) {
  useEffect(() => {
    if (!image) return;
    const handleKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [image, onClose]);

  if (!image) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={image.title || 'Image preview'}
      onClick={onClose}
    >
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span>{image.title || 'Image preview'}</span>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close image preview"
          >
            <CloseIcon size={17} />
          </button>
        </div>
        <div className="modal-body">
          <img src={image.src} alt={image.title || 'Preview'} />
        </div>
      </div>
    </div>
  );
}
