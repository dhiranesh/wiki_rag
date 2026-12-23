import React, { useEffect, useRef, useState } from 'react';
import {
  ImageIcon,
  SendIcon,
  StopIcon,
  CloseIcon,
  AlertIcon,
} from './Icons.jsx';
import { formatBytes, readImageFile } from '../utils/image.js';

export default function MessageInput({
  value,
  onChange,
  attachedImage,
  onAttachImage,
  onRemoveImage,
  onSend,
  onStop,
  isGenerating,
  onZoomImage,
}) {
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);
  const [imageError, setImageError] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Auto-grow textarea height smoothly
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const handleFile = async (file) => {
    if (!file) return;
    setImageError(null);
    try {
      const processed = await readImageFile(file);
      onAttachImage(processed);
    } catch (err) {
      setImageError(err.message);
    }
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      await handleFile(file);
    }
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      await handleFile(file);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragOver) setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setIsDragOver(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isGenerating && (value.trim() || attachedImage)) {
        onSend();
      }
    }
  };

  const canSend = !isGenerating && Boolean(value.trim() || attachedImage);

  return (
    <div className="composer-outer">
      <div className="composer-container">
        <div
          className={`composer-box ${isDragOver ? 'drag-over' : ''}`}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
        >
          {isDragOver && (
            <div className="composer-drag-overlay">
              <ImageIcon size={20} />
              <span>Drop a JPEG or PNG image to attach</span>
            </div>
          )}

          {imageError && (
            <div className="composer-error" role="alert">
              <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                <AlertIcon size={15} />
                <span>{imageError}</span>
              </div>
              <button
                type="button"
                onClick={() => setImageError(null)}
                aria-label="Dismiss error"
              >
                <CloseIcon size={14} />
              </button>
            </div>
          )}

          {attachedImage && (
            <div className="attachment-strip">
              <img
                src={attachedImage.dataUrl}
                alt={attachedImage.name}
                className="attachment-thumb"
                onClick={() =>
                  onZoomImage({
                    src: attachedImage.dataUrl,
                    title: attachedImage.name,
                  })
                }
                title="Click to preview full image"
              />
              <div className="attachment-info">
                <div className="attachment-name">{attachedImage.name}</div>
                <div className="attachment-meta">
                  {attachedImage.formatLabel} · {formatBytes(attachedImage.size)}
                  {attachedImage.width && attachedImage.height
                    ? ` · ${attachedImage.width} × ${attachedImage.height} px`
                    : ''}
                </div>
              </div>
              <button
                type="button"
                className="attachment-remove"
                onClick={onRemoveImage}
                aria-label="Remove attached image"
                title="Remove image"
              >
                <CloseIcon size={15} />
              </button>
            </div>
          )}

          <textarea
            ref={textareaRef}
            className="composer-textarea"
            rows={2}
            placeholder="Type your question here, or drop a chart/table image…"
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            aria-label="Chat message input"
          />

          <div className="composer-toolbar">
            <div className="composer-tools-left">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,.jpg,.jpeg,.png"
                onChange={handleFileChange}
                hidden
              />
              <button
                type="button"
                className="attach-btn"
                onClick={() => fileInputRef.current?.click()}
                disabled={isGenerating}
              >
                <ImageIcon size={15} />
                <span>{attachedImage ? 'Replace image' : 'Add image'}</span>
              </button>

              <span className="supported-types-note">
                Supported image types: <strong>JPEG, PNG</strong>
              </span>
            </div>

            <div className="composer-tools-right">
              <span className="kbd-hint">Enter to send · Shift+Enter newline</span>

              {isGenerating ? (
                <button
                  type="button"
                  className="send-btn stop"
                  onClick={onStop}
                  aria-label="Stop generating"
                >
                  <StopIcon size={13} />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="send-btn"
                  onClick={onSend}
                  disabled={!canSend}
                  aria-label="Send message"
                >
                  <SendIcon size={14} />
                  <span>Send</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
