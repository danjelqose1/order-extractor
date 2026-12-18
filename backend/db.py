from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    selectinload,
    sessionmaker,
)

from utils_text import build_signature, extract_client_hint, normalize_order_number
from time_utils import (
    current_platform_year,
    parse_platform_filter_datetime,
    platform_year_utc_bounds,
    utc_isoformat,
)

# Allow Render to override the local data path
DB_DIR = os.getenv("DB_DIR", "data")  # defaults to ./data when local
DB_FILENAME = "orders.db"
DB_PATH = os.path.join(DB_DIR, DB_FILENAME)

ORDER_STATUS_SEQUENCE = (
    "draft",
    "reviewed",
    "approved",
    "in_production",
    "completed",
    "archived",
)
ORDER_STATUS_LABELS = {
    "draft": "Draft",
    "reviewed": "Reviewed",
    "approved": "Approved",
    "in_production": "In Production",
    "completed": "Completed",
    "archived": "Archived",
}
ORDER_STATUS_ALIASES = {
    "draft": "draft",
    "reviewed": "reviewed",
    "approve": "approved",
    "approved": "approved",
    "in production": "in_production",
    "in-production": "in_production",
    "in_production": "in_production",
    "inproduction": "in_production",
    "completed": "completed",
    "complete": "completed",
    "archived": "archived",
    "archive": "archived",
}
REEXTRACT_PROTECTED_STATUSES = {"reviewed", "approved", "in_production", "completed", "archived"}
APPROVABLE_STATUSES = {"draft", "reviewed"}
PROCESSING_ELIGIBLE_STATUSES = {"approved", "in_production", "completed"}
MANUAL_ORDER_STATUSES = ("draft", "approved", "processing", "finished", "cancelled")


def normalize_order_status(status: Optional[str], default: str = "draft") -> str:
    raw = (status or "").strip().lower()
    if not raw:
        return default
    return ORDER_STATUS_ALIASES.get(raw, default)


def order_status_label(status: Optional[str]) -> str:
    normalized = normalize_order_status(status)
    return ORDER_STATUS_LABELS.get(normalized, ORDER_STATUS_LABELS["draft"])


def is_processing_eligible_status(status: Optional[str]) -> bool:
    return normalize_order_status(status) in PROCESSING_ELIGIBLE_STATUSES


def _ensure_data_dir() -> None:
    os.makedirs(DB_DIR, exist_ok=True)


_ensure_data_dir()

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    future=True,
    echo=False,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
_transaction_session: ContextVar[Optional[Session]] = ContextVar("platform_transaction", default=None)


class Base(DeclarativeBase):
    pass


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (UniqueConstraint("hash", name="uq_orders_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    source: Mapped[str] = mapped_column(String(20))
    client_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    client_hint: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    order_numbers_raw: Mapped[str] = mapped_column("order_numbers", Text, default="")
    units_total: Mapped[int] = mapped_column(Integer, default=0)
    area_total: Mapped[float] = mapped_column(Float, default=0.0)
    hash: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True)
    source_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    parent_order_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source_metadata: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="draft")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    rows: Mapped[List["OrderRow"]] = relationship(
        back_populates="order",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    extraction: Mapped[Optional["Extraction"]] = relationship(
        back_populates="order",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )
    status_events: Mapped[List["OrderStatusEvent"]] = relationship(
        back_populates="order",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="OrderStatusEvent.changed_at",
    )

    @property
    def order_numbers(self) -> List[str]:
        raw = self.order_numbers_raw or ""
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [str(x) for x in data if x]
        except Exception:
            pass
        return [part.strip() for part in raw.split(",") if part.strip()]

    @order_numbers.setter
    def order_numbers(self, values: Iterable[str]) -> None:
        if values is None:
            self.order_numbers_raw = ""
            return
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        self.order_numbers_raw = json.dumps(sorted(set(cleaned)), ensure_ascii=True)


class SmartPdfIssuer(Base):
    __tablename__ = "smart_pdf_issuers"

    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    issuer: Mapped[str] = mapped_column(String(32))


class SmartPrice(Base):
    __tablename__ = "smart_prices"

    glass: Mapped[str] = mapped_column(Text, primary_key=True)
    customer: Mapped[str] = mapped_column(Text, primary_key=True)
    rate: Mapped[str] = mapped_column(String(32))


class PricedPDF(Base):
    __tablename__ = "priced_pdfs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    created: Mapped[int] = mapped_column(Integer)
    saved: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total: Mapped[str] = mapped_column(String(32))
    snapshot: Mapped[str] = mapped_column(Text)
    pdf: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)


class OrderRow(Base):
    __tablename__ = "order_rows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    order_number: Mapped[str] = mapped_column(String, default="")
    type: Mapped[str] = mapped_column(String)
    dimension: Mapped[str] = mapped_column(String, default="")
    position: Mapped[str] = mapped_column(String, default="")
    quantity: Mapped[int] = mapped_column(Integer, default=0)
    area: Mapped[float] = mapped_column(Float, default=0.0)

    order: Mapped[Order] = relationship(back_populates="rows")


class Extraction(Base):
    __tablename__ = "extractions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), unique=True)
    raw_input: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    llm_output_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prepared_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_used: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    order: Mapped[Order] = relationship(back_populates="extraction")


class Correction(Base):
    __tablename__ = "corrections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pattern_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    pattern_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    before_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    after_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hits: Mapped[int] = mapped_column(Integer, default=1)
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class OrderStatusEvent(Base):
    __tablename__ = "order_status_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    from_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    to_status: Mapped[str] = mapped_column(String(20), nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    order: Mapped[Order] = relationship(back_populates="status_events")


class OrderRevision(Base):
    """Immutable order snapshot saved before an approved order is reopened."""

    __tablename__ = "order_revisions"
    __table_args__ = (
        UniqueConstraint("order_id", "revision_number", name="uq_order_revisions_order_number"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class ManualOrder(Base):
    __tablename__ = "manual_orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_name: Mapped[str] = mapped_column(String(255), nullable=False)
    order_number: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    order_date: Mapped[str] = mapped_column(String(10), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="draft", index=True)
    source: Mapped[str] = mapped_column(String(20), default="manual", nullable=False)
    manual_format: Mapped[str] = mapped_column(String(40), default="standard", nullable=False)
    raw_values_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    rows: Mapped[List["ManualOrderRow"]] = relationship(
        back_populates="manual_order",
        cascade="all, delete-orphan",
        order_by="ManualOrderRow.id",
    )


class ManualOrderRow(Base):
    __tablename__ = "manual_order_rows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    manual_order_id: Mapped[int] = mapped_column(
        ForeignKey("manual_orders.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    position: Mapped[str] = mapped_column(String(80), default="")
    section: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    client_position: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    index_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    glass_type: Mapped[str] = mapped_column(String(255), nullable=False)
    width_mm: Mapped[float] = mapped_column(Float, nullable=False)
    height_mm: Mapped[float] = mapped_column(Float, nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    calculated_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    area_override_m2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    final_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    manual_order: Mapped[ManualOrder] = relationship(back_populates="rows")


class ManualGlassType(Base):
    __tablename__ = "manual_glass_types"
    __table_args__ = (UniqueConstraint("normalized_name", name="uq_manual_glass_types_normalized_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    usage_count: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ManualClient(Base):
    __tablename__ = "manual_clients"
    __table_args__ = (UniqueConstraint("normalized_name", name="uq_manual_clients_normalized_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    usage_count: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ManualPrintSetting(Base):
    __tablename__ = "manual_print_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ProductionSheetExample(Base):
    __tablename__ = "production_sheet_examples"

    source_digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    example_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True,
                                               default=lambda: datetime.now(timezone.utc))


class ProcessingBatch(Base):
    __tablename__ = "processing_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    order_number: Mapped[Optional[str]] = mapped_column(String(80), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(40), default="created")
    requested_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    forced: Mapped[bool] = mapped_column(Boolean, default=False)
    summary_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class ProductionFile(Base):
    __tablename__ = "production_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    processing_batch_id: Mapped[int] = mapped_column(ForeignKey("processing_batches.id", ondelete="CASCADE"), index=True)
    order_number: Mapped[Optional[str]] = mapped_column(String(80), nullable=True, index=True)
    file_type: Mapped[str] = mapped_column(String(40), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    download_url: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="ready")


class TelegramFile(Base):
    __tablename__ = "telegram_files"
    __table_args__ = (UniqueConstraint("telegram_update_id", name="uq_telegram_files_update_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    source: Mapped[str] = mapped_column(String(40), default="telegram", index=True)
    telegram_update_id: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    stored_filename: Mapped[str] = mapped_column(Text, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(120), default="application/pdf")
    file_size: Mapped[int] = mapped_column(Integer, default=0)
    file_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    telegram_file_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    telegram_chat_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True, index=True)
    telegram_message_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True, index=True)
    telegram_sender_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    telegram_caption: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    linked_order_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    extraction_status: Mapped[str] = mapped_column(String(40), default="received", index=True)
    duplicate_status: Mapped[str] = mapped_column(String(40), default="unique", index=True)
    duplicate_of_file_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    duplicate_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    touched: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    touched_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    touched_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    labels_printed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    labels_printed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    linked_order_opened: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    linked_order_opened_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    pdf_printed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    pdf_printed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    queued_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    download_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    downloaded_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    download_retry_count: Mapped[int] = mapped_column(Integer, default=0)
    processing_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    intake_reply_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    outcome_reply_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    suppress_telegram_replies: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)


class WhatsAppFile(Base):
    __tablename__ = "whatsapp_files"
    __table_args__ = (UniqueConstraint("wa_message_id", name="uq_whatsapp_files_message_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    wa_message_id: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    source: Mapped[str] = mapped_column(String(40), default="whatsapp", index=True)
    sender: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    timestamp: Mapped[Optional[str]] = mapped_column(String(80), nullable=True, index=True)
    media_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(120), nullable=False)
    media_sha256: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    file_size: Mapped[int] = mapped_column(Integer, default=0)
    local_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(40), default="pending", index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    linked_order_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    raw_metadata: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    touched: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class WorkspaceAction(Base):
    __tablename__ = "workspace_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    actor: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    action_type: Mapped[str] = mapped_column(String(80), nullable=False)
    order_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    order_number: Mapped[Optional[str]] = mapped_column(String(80), nullable=True, index=True)
    processing_batch_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(60), default="")
    requested_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    input_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    requires_confirmation: Mapped[bool] = mapped_column(Boolean, default=False)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class BetaSession(Base):
    """Isolated state for one experimental operator-agent run."""

    __tablename__ = "beta_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(20), nullable=False, default="shadow")
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="idle", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    approval_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approval_decision: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    approved_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # Sequence numbers are allocated by atomic UPDATE statements. Using
    # MAX(sequence) + 1 races when the browser records two semantic events at
    # the same time (for example an approval result and its decision reason).
    next_journal_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    next_teaching_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1)


class BetaJournalEntry(Base):
    """Append-only execution journal for Beta sessions."""

    __tablename__ = "beta_journal_entries"
    __table_args__ = (
        UniqueConstraint("session_id", "sequence", name="uq_beta_journal_session_sequence"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("beta_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_type: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class BetaHardRule(Base):
    """Human-curated deterministic constraints that override Beta suggestions."""

    __tablename__ = "beta_hard_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    rule_text: Mapped[str] = mapped_column(Text, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class BetaLearnedNote(Base):
    """Reviewable Beta memory, deliberately separate from hard rules and orders."""

    __tablename__ = "beta_learned_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    note_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_session_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("beta_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class BetaTeachingEvent(Base):
    """A semantic operator action captured during an isolated Teach Mode run."""

    __tablename__ = "beta_teaching_events"
    __table_args__ = (
        UniqueConstraint("session_id", "sequence", name="uq_beta_teaching_session_sequence"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("beta_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    module: Mapped[str] = mapped_column(String(40), nullable=False, default="Other", index=True)
    order_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    order_number: Mapped[Optional[str]] = mapped_column(String(120), nullable=True, index=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class BetaTeachingWorkflow(Base):
    """Reviewable workflow synthesized from one Teach Mode session."""

    __tablename__ = "beta_teaching_workflows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_session_id: Mapped[int] = mapped_column(
        ForeignKey("beta_sessions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="draft", index=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    workflow_json: Mapped[str] = mapped_column(Text, nullable=False)
    reviewed_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


def _ensure_schema() -> None:
    with engine.begin() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
        beta_session_info = conn.execute(text("PRAGMA table_info(beta_sessions)")).fetchall()
        beta_session_columns = {row[1] for row in beta_session_info}
        if beta_session_columns:
            if "next_journal_sequence" not in beta_session_columns:
                conn.execute(
                    text(
                        "ALTER TABLE beta_sessions ADD COLUMN "
                        "next_journal_sequence INTEGER NOT NULL DEFAULT 1"
                    )
                )
            if "next_teaching_sequence" not in beta_session_columns:
                conn.execute(
                    text(
                        "ALTER TABLE beta_sessions ADD COLUMN "
                        "next_teaching_sequence INTEGER NOT NULL DEFAULT 1"
                    )
                )
            conn.execute(
                text(
                    "UPDATE beta_sessions SET next_journal_sequence = "
                    "MAX(COALESCE(next_journal_sequence, 1), COALESCE(("
                    "SELECT MAX(sequence) + 1 FROM beta_journal_entries "
                    "WHERE beta_journal_entries.session_id = beta_sessions.id), 1))"
                )
            )
            conn.execute(
                text(
                    "UPDATE beta_sessions SET next_teaching_sequence = "
                    "MAX(COALESCE(next_teaching_sequence, 1), COALESCE(("
                    "SELECT MAX(sequence) + 1 FROM beta_teaching_events "
                    "WHERE beta_teaching_events.session_id = beta_sessions.id), 1))"
                )
            )
        info = conn.execute(text("PRAGMA table_info(orders)")).fetchall()
        columns = {row[1] for row in info}
        if "client_name" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN client_name TEXT"))
        if "status" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN status TEXT DEFAULT 'draft'"))
        if "notes" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN notes TEXT"))
        if "updated_at" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN updated_at TEXT"))
        if "source_hash" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN source_hash TEXT"))
        if "version" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN version INTEGER DEFAULT 1"))
        if "parent_order_id" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN parent_order_id INTEGER"))
        if "confidence" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN confidence REAL"))
        if "source_metadata" not in columns:
            conn.execute(text("ALTER TABLE orders ADD COLUMN source_metadata TEXT"))
        info_rows = conn.execute(text("PRAGMA table_info(orders)")).fetchall()
        columns = {row[1] for row in info_rows}
        if "order_numbers" in columns:
            conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.execute(text("UPDATE orders SET updated_at = created_at WHERE updated_at IS NULL"))
        conn.execute(text("UPDATE orders SET source_hash = hash WHERE source_hash IS NULL AND hash IS NOT NULL"))
        conn.execute(text("UPDATE orders SET version = 1 WHERE version IS NULL OR version < 1"))

        telegram_info = conn.execute(text("PRAGMA table_info(telegram_files)")).fetchall()
        telegram_columns = {row[1] for row in telegram_info}
        telegram_additions = {
            "telegram_update_id": "TEXT",
            "download_started_at": "DATETIME",
            "downloaded_at": "DATETIME",
            "download_retry_count": "INTEGER DEFAULT 0",
            "intake_reply_sent_at": "DATETIME",
            "outcome_reply_sent_at": "DATETIME",
            "suppress_telegram_replies": "BOOLEAN NOT NULL DEFAULT 0",
        }
        for column_name, column_type in telegram_additions.items():
            if column_name not in telegram_columns:
                conn.execute(text(f"ALTER TABLE telegram_files ADD COLUMN {column_name} {column_type}"))
        # SQLite permits multiple NULL values in a regular unique index. Keep
        # this non-partial so INSERT ... ON CONFLICT(telegram_update_id) works
        # on upgraded databases as well as newly-created ones.
        conn.execute(text("DROP INDEX IF EXISTS uq_telegram_files_update_id"))
        conn.execute(
            text(
                "CREATE UNIQUE INDEX uq_telegram_files_update_id "
                "ON telegram_files (telegram_update_id)"
            )
        )
        conn.execute(
            text(
                "UPDATE telegram_files SET download_retry_count = 0 "
                "WHERE download_retry_count IS NULL"
            )
        )
        # Rows from before durable intake predate reply markers. Treat their
        # historical notifications as complete so a deployment does not resend
        # messages for the entire Telegram archive.
        conn.execute(
            text(
                "UPDATE telegram_files "
                "SET intake_reply_sent_at = COALESCE(received_at, created_at) "
                "WHERE telegram_update_id IS NULL AND intake_reply_sent_at IS NULL"
            )
        )
        conn.execute(
            text(
                "UPDATE telegram_files "
                "SET outcome_reply_sent_at = COALESCE(processed_at, received_at, created_at) "
                "WHERE telegram_update_id IS NULL "
                "AND extraction_status IN ('extracted', 'duplicate', 'failed', 'too_large', "
                "'unsupported', 'missing_file_id') "
                "AND outcome_reply_sent_at IS NULL"
            )
        )
        conn.execute(text("UPDATE orders SET status = 'draft' WHERE status IS NULL OR TRIM(status) = ''"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_orders_source_hash ON orders(source_hash)"))
        telegram_info = conn.execute(text("PRAGMA table_info(telegram_files)")).fetchall()
        telegram_columns = {row[1] for row in telegram_info}
        if telegram_columns:
            if "telegram_file_id" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN telegram_file_id TEXT"))
            if "telegram_caption" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN telegram_caption TEXT"))
            if "touched" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN touched BOOLEAN DEFAULT 0"))
            if "touched_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN touched_at TEXT"))
            if "touched_by" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN touched_by TEXT"))
            if "labels_printed" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN labels_printed BOOLEAN DEFAULT 0"))
            if "labels_printed_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN labels_printed_at TEXT"))
            if "linked_order_opened" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN linked_order_opened BOOLEAN DEFAULT 0"))
            if "linked_order_opened_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN linked_order_opened_at TEXT"))
            if "pdf_printed" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN pdf_printed BOOLEAN DEFAULT 0"))
            if "pdf_printed_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN pdf_printed_at TEXT"))
            if "deleted" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN deleted BOOLEAN DEFAULT 0"))
            if "deleted_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN deleted_at TEXT"))
            if "queued_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN queued_at TEXT"))
            if "processing_started_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN processing_started_at TEXT"))
            if "processed_at" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN processed_at TEXT"))
            if "retry_count" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN retry_count INTEGER DEFAULT 0"))
            if "last_error" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN last_error TEXT"))
            if "file_sha256" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN file_sha256 TEXT"))
            if "duplicate_status" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN duplicate_status TEXT DEFAULT 'unique'"))
            if "duplicate_of_file_id" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN duplicate_of_file_id INTEGER"))
            if "duplicate_reason" not in telegram_columns:
                conn.execute(text("ALTER TABLE telegram_files ADD COLUMN duplicate_reason TEXT"))
            conn.execute(text("UPDATE telegram_files SET touched = 0 WHERE touched IS NULL"))
            conn.execute(text("UPDATE telegram_files SET labels_printed = 0 WHERE labels_printed IS NULL"))
            conn.execute(text("UPDATE telegram_files SET linked_order_opened = 0 WHERE linked_order_opened IS NULL"))
            conn.execute(text("UPDATE telegram_files SET pdf_printed = 0 WHERE pdf_printed IS NULL"))
            conn.execute(text("UPDATE telegram_files SET deleted = 0 WHERE deleted IS NULL"))
            conn.execute(text("UPDATE telegram_files SET retry_count = 0 WHERE retry_count IS NULL"))
            conn.execute(text("UPDATE telegram_files SET duplicate_status = 'unique' WHERE duplicate_status IS NULL OR TRIM(duplicate_status) = ''"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_telegram_files_file_sha256 ON telegram_files(file_sha256)"))
        whatsapp_info = conn.execute(text("PRAGMA table_info(whatsapp_files)")).fetchall()
        whatsapp_columns = {row[1] for row in whatsapp_info}
        if whatsapp_columns:
            if "source" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN source TEXT DEFAULT 'whatsapp'"))
            if "touched" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN touched BOOLEAN DEFAULT 0"))
            if "file_size" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN file_size INTEGER DEFAULT 0"))
            if "linked_order_id" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN linked_order_id INTEGER"))
            if "raw_metadata" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN raw_metadata TEXT"))
            if "deleted" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN deleted BOOLEAN DEFAULT 0"))
            if "deleted_at" not in whatsapp_columns:
                conn.execute(text("ALTER TABLE whatsapp_files ADD COLUMN deleted_at TEXT"))
            conn.execute(text("UPDATE whatsapp_files SET source = 'whatsapp' WHERE source IS NULL OR TRIM(source) = ''"))
            conn.execute(text("UPDATE whatsapp_files SET touched = 0 WHERE touched IS NULL"))
            conn.execute(text("UPDATE whatsapp_files SET file_size = 0 WHERE file_size IS NULL"))
            conn.execute(text("UPDATE whatsapp_files SET deleted = 0 WHERE deleted IS NULL"))

        manual_order_info = conn.execute(text("PRAGMA table_info(manual_orders)")).fetchall()
        manual_order_columns = {row[1] for row in manual_order_info}
        if manual_order_columns and "raw_values_json" not in manual_order_columns:
            conn.execute(text("ALTER TABLE manual_orders ADD COLUMN raw_values_json TEXT"))
        if manual_order_columns and "manual_format" not in manual_order_columns:
            conn.execute(
                text(
                    "ALTER TABLE manual_orders "
                    "ADD COLUMN manual_format TEXT DEFAULT 'standard'"
                )
            )
        if manual_order_columns:
            conn.execute(
                text(
                    "UPDATE manual_orders SET manual_format = 'standard' "
                    "WHERE manual_format IS NULL OR TRIM(manual_format) = ''"
                )
            )

        manual_row_info = conn.execute(text("PRAGMA table_info(manual_order_rows)")).fetchall()
        manual_row_columns = {row[1] for row in manual_row_info}
        manual_row_additions = {
            "section": "TEXT",
            "client_position": "TEXT",
            "index_number": "INTEGER",
        }
        for column_name, column_type in manual_row_additions.items():
            if manual_row_columns and column_name not in manual_row_columns:
                conn.execute(
                    text(
                        f"ALTER TABLE manual_order_rows "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
                )


def _normalize_client_name(*values: Any) -> Optional[str]:
    for value in values:
        if value is None:
            continue
        text_value = str(value).strip()
        if text_value and text_value not in {"-", "\u2014"}:
            return text_value
    return None


def _client_name_from_payload(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    direct = _normalize_client_name(
        payload.get("client_name"),
        payload.get("clientName"),
        payload.get("client"),
    )
    if direct:
        return direct
    meta = payload.get("_meta")
    if isinstance(meta, dict):
        parsed = meta.get("parsed_result")
        nested = _client_name_from_payload(parsed)
        if nested:
            return nested
    data = payload.get("data")
    if isinstance(data, dict):
        return _client_name_from_payload(data)
    return None


def _client_name_from_extraction(extraction: Optional["Extraction"]) -> Optional[str]:
    if not extraction or not extraction.llm_output_json:
        return None
    try:
        payload = json.loads(extraction.llm_output_json)
    except Exception:
        return None
    return _client_name_from_payload(payload)


def init_db() -> None:
    _ensure_data_dir()
    Base.metadata.create_all(engine, checkfirst=True)
    _ensure_schema()
    from flete_dalje_schema import migrate_client_numbering
    migrate_client_numbering(engine)
    # Reserve existing identifiers so deleting an order never lets SQLite reuse
    # its public MCP reference. No order contents are copied into these sequences.
    with engine.begin() as conn:
        conn.execute(text("INSERT OR IGNORE INTO manual_order_ids (id) SELECT id FROM manual_orders"))
        conn.execute(text("INSERT OR IGNORE INTO extracted_order_ids (id) SELECT id FROM orders"))
    backfilled = backfill_telegram_file_hashes()
    print(f"[db] Backfilled SHA-256 for {backfilled} Telegram file(s).")
    backfilled_glass_types = backfill_manual_glass_types()
    print(f"[db] Backfilled {backfilled_glass_types} manual glass type(s).")
    backfilled_clients = backfill_manual_clients()
    print(f"[db] Backfilled {backfilled_clients} manual client(s).")


@contextmanager
def get_session() -> Iterator[Session]:
    existing = _transaction_session.get()
    if existing is not None:
        yield existing
        existing.flush()
        return
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def read_session() -> Iterator[Session]:
    """Reuse a service transaction when present; ordinary API reads remain unchanged."""
    existing = _transaction_session.get()
    if existing is not None:
        existing.flush()
        yield existing
    else:
        with SessionLocal() as session:
            yield session


@contextmanager
def atomic_workflow() -> Iterator[Session]:
    """Serialize SQLite writers before checking versions or idempotency keys."""
    with SessionLocal() as session:
        session.execute(text("BEGIN IMMEDIATE"))
        token = _transaction_session.set(session)
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            _transaction_session.reset(token)


def _serialize_order(order: Order, include_rows: bool = False) -> Dict[str, Any]:
    normalized_status = normalize_order_status(order.status)
    client_name = _normalize_client_name(order.client_name, _client_name_from_extraction(order.extraction))
    client_legacy = client_name or _normalize_client_name(order.client_hint) or ""
    source_metadata: Dict[str, Any] = {}
    if order.source_metadata:
        try:
            parsed_metadata = json.loads(order.source_metadata)
            if isinstance(parsed_metadata, dict):
                source_metadata = parsed_metadata
        except Exception:
            source_metadata = {}
    data: Dict[str, Any] = {
        "id": order.id,
        "created_at": utc_isoformat(order.created_at),
        "updated_at": utc_isoformat(order.updated_at or order.created_at),
        "source": order.source,
        "client_name": client_name or "",
        "clientName": client_name or "",
        "client": client_legacy,
        "client_hint": order.client_hint,
        "order_numbers": order.order_numbers,
        "units_total": order.units_total,
        "area_total": order.area_total,
        "hash": order.hash,
        "source_hash": order.source_hash or order.hash,
        "version": int(order.version or 1),
        "parent_order_id": order.parent_order_id,
        "confidence": order.confidence,
        "source_metadata": source_metadata,
        "status": normalized_status,
        "status_label": order_status_label(normalized_status),
        "notes": order.notes,
    }
    if include_rows:
        data["rows"] = [
            {
                "id": row.id,
                "order_number": row.order_number,
                "type": row.type,
                "dimension": row.dimension,
                "position": row.position,
                "quantity": row.quantity,
                "area": row.area,
            }
            for row in order.rows
        ]
    return data


def _serialize_extraction(extraction: Optional[Extraction]) -> Optional[Dict[str, Any]]:
    if not extraction:
        return None
    return {
        "id": extraction.id,
        "order_id": extraction.order_id,
        "raw_input": extraction.raw_input,
        "llm_output_json": extraction.llm_output_json,
        "prepared_text": extraction.prepared_text,
        "model_used": extraction.model_used,
    }


def _serialize_telegram_file(file: TelegramFile, order: Optional[Order] = None) -> Dict[str, Any]:
    linked_order = _serialize_order(order, include_rows=False) if order else None
    return {
        "id": file.id,
        "created_at": utc_isoformat(file.created_at),
        "received_at": utc_isoformat(file.received_at),
        "source": file.source,
        "telegram_update_id": file.telegram_update_id,
        "original_filename": file.original_filename,
        "stored_filename": file.stored_filename,
        "file_path": file.file_path,
        "mime_type": file.mime_type,
        "file_size": file.file_size,
        "file_sha256": file.file_sha256,
        "telegram_file_id": file.telegram_file_id,
        "telegram_chat_id": file.telegram_chat_id,
        "telegram_message_id": file.telegram_message_id,
        "telegram_sender_name": file.telegram_sender_name,
        "telegram_caption": file.telegram_caption,
        "linked_order_id": file.linked_order_id,
        "linked_order": linked_order,
        "extraction_status": file.extraction_status,
        "duplicate_status": file.duplicate_status or "unique",
        "duplicate_of_file_id": file.duplicate_of_file_id,
        "duplicate_reason": file.duplicate_reason,
        "touched": bool(file.touched),
        "touched_at": utc_isoformat(file.touched_at),
        "touched_by": file.touched_by,
        "labels_printed": bool(file.labels_printed),
        "labels_printed_at": utc_isoformat(file.labels_printed_at),
        "linked_order_opened": bool(file.linked_order_opened),
        "linked_order_opened_at": utc_isoformat(file.linked_order_opened_at),
        "pdf_printed": bool(file.pdf_printed),
        "pdf_printed_at": utc_isoformat(file.pdf_printed_at),
        "deleted": bool(file.deleted),
        "deleted_at": utc_isoformat(file.deleted_at),
        "queued_at": utc_isoformat(file.queued_at),
        "download_started_at": utc_isoformat(file.download_started_at),
        "downloaded_at": utc_isoformat(file.downloaded_at),
        "download_retry_count": int(file.download_retry_count or 0),
        "processing_started_at": utc_isoformat(file.processing_started_at),
        "processed_at": utc_isoformat(file.processed_at),
        "retry_count": int(file.retry_count or 0),
        "last_error": file.last_error,
        "intake_reply_sent_at": utc_isoformat(file.intake_reply_sent_at),
        "outcome_reply_sent_at": utc_isoformat(file.outcome_reply_sent_at),
        "suppress_telegram_replies": file.suppress_telegram_replies,
        "view_url": f"/telegram-files/{file.id}/view",
        "download_url": f"/telegram-files/{file.id}/download",
    }


def _serialize_whatsapp_file(file: WhatsAppFile, order: Optional[Order] = None) -> Dict[str, Any]:
    linked_order = _serialize_order(order, include_rows=False) if order else None
    return {
        "id": file.id,
        "created_at": utc_isoformat(file.created_at),
        "updated_at": utc_isoformat(file.updated_at or file.created_at),
        "wa_message_id": file.wa_message_id,
        "source": file.source or "whatsapp",
        "sender": file.sender,
        "timestamp": file.timestamp,
        "media_id": file.media_id,
        "filename": file.filename,
        "mime_type": file.mime_type,
        "media_sha256": file.media_sha256,
        "file_size": int(file.file_size or 0),
        "has_file": bool(file.local_path),
        "local_path": file.local_path,
        "status": file.status,
        "error_message": file.error_message,
        "linked_order_id": file.linked_order_id,
        "linked_order": linked_order,
        "touched": bool(file.touched),
        "deleted": bool(file.deleted),
        "deleted_at": utc_isoformat(file.deleted_at),
        "view_url": f"/api/whatsapp/files/{file.id}/view",
        "download_url": f"/api/whatsapp/files/{file.id}/download",
    }


def _serialize_status_events(events: Sequence[OrderStatusEvent]) -> List[Dict[str, Any]]:
    serialized: List[Dict[str, Any]] = []
    for event in events:
        from_status = normalize_order_status(event.from_status) if event.from_status else None
        to_status = normalize_order_status(event.to_status)
        serialized.append(
            {
                "id": event.id,
                "from_status": from_status,
                "from_status_label": order_status_label(from_status) if from_status else None,
                "to_status": to_status,
                "to_status_label": order_status_label(to_status),
                "note": event.note,
                "reason": event.reason,
                "changed_at": utc_isoformat(event.changed_at),
            }
        )
    return serialized


def _compute_totals(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    units = 0
    area = 0.0
    numbers = set()
    for row in rows:
        try:
            units += int(row.get("quantity") or 0)
        except Exception:
            pass
        try:
            area += float(row.get("area") or 0.0)
        except Exception:
            pass
        num = normalize_order_number(row.get("order_number", ""))
        if num:
            numbers.add(num)
    return {"units": units, "area": round(area, 3), "order_numbers": sorted(numbers)}


def _build_versioned_hash(base_hash: str, version: int) -> str:
    cleaned = (base_hash or "").strip()
    if not cleaned:
        return ""
    if version <= 1:
        return cleaned[:64]
    suffix = f"::v{version}"
    if len(cleaned) + len(suffix) <= 64:
        return f"{cleaned}{suffix}"
    digest = hashlib.sha1(f"{cleaned}:{version}".encode("utf-8", "ignore")).hexdigest()
    return digest[:64]


def _next_version_for_source_hash(session: Session, source_hash: str) -> int:
    if not source_hash:
        return 1
    max_version = session.execute(
        select(func.max(Order.version)).where(func.coalesce(Order.source_hash, Order.hash) == source_hash)
    ).scalar_one_or_none()
    return int(max_version or 0) + 1


def _record_status_event(
    session: Session,
    *,
    order_id: int,
    from_status: Optional[str],
    to_status: str,
    note: Optional[str] = None,
    reason: Optional[str] = None,
    allow_same_status: bool = False,
) -> None:
    normalized_to = normalize_order_status(to_status)
    normalized_from = normalize_order_status(from_status) if from_status else None
    if normalized_from == normalized_to and not allow_same_status:
        return
    session.add(
        OrderStatusEvent(
            order_id=order_id,
            from_status=normalized_from,
            to_status=normalized_to,
            note=(note or "").strip() or None,
            reason=(reason or "").strip() or None,
        )
    )


def _can_transition_status(from_status: str, to_status: str) -> bool:
    source = normalize_order_status(from_status)
    target = normalize_order_status(to_status)
    if source == target:
        return True
    allowed_map = {
        "draft": {"reviewed", "approved", "archived"},
        "reviewed": {"draft", "approved", "archived"},
        "approved": {"in_production", "completed", "archived"},
        "in_production": {"completed", "archived"},
        "completed": {"archived"},
        "archived": set(),
    }
    return target in allowed_map.get(source, set())


def insert_extraction_with_rows(
    *,
    source: str,
    rows: List[Dict[str, Any]],
    raw_input: Optional[str],
    prepared_text: Optional[str],
    llm_output_json: str,
    model_used: Optional[str],
    hash_value: Optional[str],
    confidence: Optional[float] = None,
    client_name: Optional[str] = None,
    source_metadata: Optional[Dict[str, Any]] = None,
    reuse_existing: bool = False,
) -> Dict[str, Any]:
    if not rows:
        raise ValueError("rows are required to insert extraction")

    totals = _compute_totals(rows)
    normalized_client_name = _normalize_client_name(client_name)
    client_hint = extract_client_hint(raw_input or prepared_text or "")
    canonical_hash = (hash_value or "").strip() or None
    metadata_json = (
        json.dumps(source_metadata, ensure_ascii=False, sort_keys=True)
        if isinstance(source_metadata, dict) and source_metadata
        else None
    )

    with get_session() as session:
        order: Optional[Order] = None
        if canonical_hash:
            order = session.execute(
                select(Order)
                .where(or_(Order.hash == canonical_hash, Order.source_hash == canonical_hash))
                .order_by(Order.created_at.desc())
            ).scalars().first()

        created_new_version = False
        protected_order_id: Optional[int] = None

        if order and reuse_existing:
            return {"order_id": order.id, "status": normalize_order_status(order.status), "reused_existing": True}

        if not order:
            order = Order(
                id=_reserve_order_id(session, ExtractedOrderId),
                source=source,
                client_name=normalized_client_name,
                client_hint=client_hint,
                hash=canonical_hash,
                source_hash=canonical_hash,
                version=1,
                status="draft",
                confidence=confidence,
                source_metadata=metadata_json,
            )
            session.add(order)
            session.flush()
            _record_status_event(
                session,
                order_id=order.id,
                from_status=None,
                to_status="draft",
                reason="initial_extract",
            )
        else:
            current_status = normalize_order_status(order.status)
            if current_status in REEXTRACT_PROTECTED_STATUSES:
                protected_order_id = order.id
                next_version = _next_version_for_source_hash(session, canonical_hash or (order.source_hash or order.hash or ""))
                versioned_hash = _build_versioned_hash(canonical_hash or (order.source_hash or order.hash or ""), next_version)
                order = Order(
                    id=_reserve_order_id(session, ExtractedOrderId),
                    source=source,
                    client_name=normalized_client_name,
                    client_hint=client_hint or "",
                    hash=versioned_hash or None,
                    source_hash=canonical_hash or (order.source_hash or order.hash),
                    version=next_version,
                    parent_order_id=protected_order_id,
                    status="draft",
                    confidence=confidence,
                    source_metadata=metadata_json,
                )
                session.add(order)
                session.flush()
                created_new_version = True
                _record_status_event(
                    session,
                    order_id=order.id,
                    from_status=None,
                    to_status="draft",
                    reason="reextract_new_version",
                )
            else:
                previous_status = normalize_order_status(order.status)
                order.source = source or order.source
                order.client_name = normalized_client_name or order.client_name
                order.client_hint = client_hint or order.client_hint
                order.status = "draft"
                order.source_hash = canonical_hash or order.source_hash or order.hash
                order.version = int(order.version or 1)
                if confidence is not None:
                    order.confidence = confidence
                if metadata_json is not None:
                    order.source_metadata = metadata_json
                if previous_status != "draft":
                    _record_status_event(
                        session,
                        order_id=order.id,
                        from_status=previous_status,
                        to_status="draft",
                        reason="reextract_reset",
                    )

        session.execute(delete(OrderRow).where(OrderRow.order_id == order.id))
        for row in rows:
            session.add(
                OrderRow(
                    order_id=order.id,
                    order_number=row.get("order_number", ""),
                    type=row.get("type") or "",
                    dimension=row.get("dimension") or "",
                    position=row.get("position") or "",
                    quantity=int(row.get("quantity") or 0),
                    area=float(row.get("area") or 0.0),
                )
            )

        order.units_total = totals["units"]
        order.area_total = totals["area"]
        order.order_numbers = totals["order_numbers"]
        order.client_name = normalized_client_name or order.client_name
        order.client_hint = client_hint or order.client_hint
        if confidence is not None:
            order.confidence = confidence
        if metadata_json is not None:
            order.source_metadata = metadata_json
        order.updated_at = datetime.now(timezone.utc)

        extraction = order.extraction
        if not extraction:
            extraction = Extraction(order_id=order.id)
            session.add(extraction)
        extraction.raw_input = raw_input
        extraction.llm_output_json = llm_output_json
        extraction.prepared_text = prepared_text
        extraction.model_used = model_used

        session.flush()

        return {
            "order_id": order.id,
            "status": normalize_order_status(order.status),
            "order_numbers": order.order_numbers,
            "client_name": order.client_name,
            "client_hint": order.client_hint,
            "version": int(order.version or 1),
            "updated_at": utc_isoformat(order.updated_at),
            "source_hash": order.source_hash or order.hash,
            "created_new_version": created_new_version,
            "protected_order_id": protected_order_id,
        }


def create_telegram_file_record(
    *,
    original_filename: str,
    stored_filename: str,
    file_path: str,
    mime_type: str,
    file_size: int,
    file_sha256: Optional[str] = None,
    telegram_update_id: Optional[Any] = None,
    telegram_file_id: Optional[str] = None,
    telegram_chat_id: Optional[Any] = None,
    telegram_message_id: Optional[Any] = None,
    telegram_sender_name: Optional[str] = None,
    telegram_caption: Optional[str] = None,
    received_at: Optional[datetime] = None,
    extraction_status: str = "received",
    queued_at: Optional[datetime] = None,
    duplicate_status: str = "unique",
    duplicate_of_file_id: Optional[int] = None,
    duplicate_reason: Optional[str] = None,
) -> Dict[str, Any]:
    with get_session() as session:
        record = TelegramFile(
            source="telegram",
            original_filename=str(original_filename or "telegram-order.pdf"),
            stored_filename=str(stored_filename or ""),
            file_path=str(file_path or ""),
            mime_type=str(mime_type or "application/pdf"),
            file_size=int(file_size or 0),
            file_sha256=str(file_sha256).strip().lower() if file_sha256 else None,
            telegram_update_id=str(telegram_update_id) if telegram_update_id is not None else None,
            telegram_file_id=str(telegram_file_id) if telegram_file_id else None,
            telegram_chat_id=str(telegram_chat_id) if telegram_chat_id is not None else None,
            telegram_message_id=str(telegram_message_id) if telegram_message_id is not None else None,
            telegram_sender_name=telegram_sender_name or None,
            telegram_caption=telegram_caption or None,
            received_at=received_at or datetime.now(timezone.utc),
            extraction_status=extraction_status or "received",
            duplicate_status=str(duplicate_status or "unique").strip().lower() or "unique",
            duplicate_of_file_id=int(duplicate_of_file_id) if duplicate_of_file_id else None,
            duplicate_reason=str(duplicate_reason).strip()[:1000] if duplicate_reason else None,
            touched=False,
            labels_printed=False,
            linked_order_opened=False,
            pdf_printed=False,
            deleted=False,
            queued_at=queued_at,
            download_retry_count=0,
            retry_count=0,
        )
        session.add(record)
        session.flush()
        return _serialize_telegram_file(record)


def create_or_get_telegram_intake(
    *,
    telegram_update_id: Any,
    original_filename: str,
    mime_type: str,
    file_size: int,
    telegram_file_id: Optional[str],
    telegram_chat_id: Optional[Any],
    telegram_message_id: Optional[Any],
    telegram_sender_name: Optional[str],
    telegram_caption: Optional[str],
    extraction_status: str,
    received_at: Optional[datetime] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Atomically create one durable Telegram intake row per update/dedupe key."""
    update_value = str(telegram_update_id or "").strip()
    if not update_value:
        raise ValueError("telegram_update_id is required")
    now = received_at or datetime.now(timezone.utc)
    values = {
        "source": "telegram",
        "telegram_update_id": update_value[:160],
        "original_filename": str(original_filename or "telegram-upload"),
        "stored_filename": "",
        "file_path": "",
        "mime_type": str(mime_type or "application/octet-stream"),
        "file_size": max(0, int(file_size or 0)),
        "telegram_file_id": str(telegram_file_id) if telegram_file_id else None,
        "telegram_chat_id": str(telegram_chat_id) if telegram_chat_id is not None else None,
        "telegram_message_id": str(telegram_message_id) if telegram_message_id is not None else None,
        "telegram_sender_name": telegram_sender_name or None,
        "telegram_caption": telegram_caption or None,
        "received_at": now,
        "extraction_status": str(extraction_status or "download_queued"),
        "duplicate_status": "unique",
        "touched": False,
        "labels_printed": False,
        "linked_order_opened": False,
        "pdf_printed": False,
        "deleted": False,
        "queued_at": now,
        "download_retry_count": 0,
        "retry_count": 0,
    }
    with get_session() as session:
        statement = (
            sqlite_insert(TelegramFile)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["telegram_update_id"])
        )
        result = session.execute(statement)
        created = bool(result.rowcount)
        record = session.execute(
            select(TelegramFile).where(TelegramFile.telegram_update_id == update_value[:160]).limit(1)
        ).scalar_one()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order), created


def backfill_telegram_file_hashes() -> int:
    backfilled = 0
    with get_session() as session:
        records = session.execute(
            select(TelegramFile)
            .where(or_(TelegramFile.file_sha256.is_(None), TelegramFile.file_sha256 == ""))
            .order_by(TelegramFile.received_at.asc(), TelegramFile.id.asc())
        ).scalars().all()
        for record in records:
            path_value = str(record.file_path or "").strip()
            if not path_value:
                continue
            try:
                if not os.path.isfile(path_value):
                    continue
                with open(path_value, "rb") as handle:
                    digest = hashlib.sha256(handle.read()).hexdigest()
            except Exception as exc:
                print(f"[db] Telegram file hash backfill skipped id={record.id}: {exc}")
                continue
            if digest:
                record.file_sha256 = digest
                backfilled += 1
        if backfilled:
            session.flush()
    return backfilled


def update_telegram_file_record(
    file_id: int,
    *,
    original_filename: Optional[str] = None,
    stored_filename: Optional[str] = None,
    file_path: Optional[str] = None,
    mime_type: Optional[str] = None,
    file_size: Optional[int] = None,
    file_sha256: Optional[str] = None,
    linked_order_id: Optional[int] = None,
    extraction_status: Optional[str] = None,
    queued_at: Optional[datetime] = None,
    download_started_at: Optional[datetime] = None,
    downloaded_at: Optional[datetime] = None,
    download_retry_count: Optional[int] = None,
    processing_started_at: Optional[datetime] = None,
    processed_at: Optional[datetime] = None,
    retry_count: Optional[int] = None,
    last_error: Optional[str] = None,
    clear_last_error: bool = False,
    duplicate_status: Optional[str] = None,
    duplicate_of_file_id: Optional[int] = None,
    duplicate_reason: Optional[str] = None,
    intake_reply_sent_at: Optional[datetime] = None,
    outcome_reply_sent_at: Optional[datetime] = None,
    suppress_telegram_replies: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        if original_filename is not None:
            record.original_filename = str(original_filename or "telegram-upload")
        if stored_filename is not None:
            record.stored_filename = str(stored_filename)
        if file_path is not None:
            record.file_path = str(file_path)
        if mime_type is not None:
            record.mime_type = str(mime_type or "application/octet-stream")
        if file_size is not None:
            record.file_size = max(0, int(file_size))
        if file_sha256 is not None:
            record.file_sha256 = str(file_sha256).strip().lower() or None
        if linked_order_id is not None:
            record.linked_order_id = int(linked_order_id)
        if extraction_status:
            record.extraction_status = extraction_status
        if duplicate_status:
            record.duplicate_status = str(duplicate_status).strip().lower() or "unique"
        if duplicate_of_file_id is not None:
            record.duplicate_of_file_id = int(duplicate_of_file_id) if duplicate_of_file_id else None
        if duplicate_reason is not None:
            record.duplicate_reason = str(duplicate_reason).strip()[:1000] or None
        if queued_at is not None:
            record.queued_at = queued_at
        if download_started_at is not None:
            record.download_started_at = download_started_at
        if downloaded_at is not None:
            record.downloaded_at = downloaded_at
        if download_retry_count is not None:
            record.download_retry_count = max(0, int(download_retry_count))
        if processing_started_at is not None:
            record.processing_started_at = processing_started_at
        if processed_at is not None:
            record.processed_at = processed_at
        if retry_count is not None:
            record.retry_count = int(retry_count)
        if clear_last_error:
            record.last_error = None
        elif last_error is not None:
            record.last_error = str(last_error)[:1000]
        if intake_reply_sent_at is not None and record.intake_reply_sent_at is None:
            record.intake_reply_sent_at = intake_reply_sent_at
        if outcome_reply_sent_at is not None and record.outcome_reply_sent_at is None:
            record.outcome_reply_sent_at = outcome_reply_sent_at
        if suppress_telegram_replies is not None:
            record.suppress_telegram_replies = suppress_telegram_replies
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def touch_telegram_file_record(file_id: int, *, touched_by: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        record.touched = True
        record.touched_at = datetime.now(timezone.utc)
        if touched_by:
            record.touched_by = str(touched_by)[:120]
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def soft_delete_telegram_file_record(file_id: int) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        if not record.deleted:
            record.deleted = True
            record.deleted_at = datetime.now(timezone.utc)
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def mark_telegram_file_labels_printed(file_id: int, *, touched_by: Optional[str] = None) -> Optional[Dict[str, Any]]:
    return _mark_telegram_file_handling(file_id, labels_printed=True, touched_by=touched_by)


def mark_telegram_file_linked_order_opened(file_id: int, *, touched_by: Optional[str] = None) -> Optional[Dict[str, Any]]:
    return _mark_telegram_file_handling(file_id, linked_order_opened=True, touched_by=touched_by)


def mark_telegram_file_pdf_printed(file_id: int) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        record.pdf_printed = True
        record.pdf_printed_at = datetime.now(timezone.utc)
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def _mark_telegram_file_handling(
    file_id: int,
    *,
    labels_printed: bool = False,
    linked_order_opened: bool = False,
    touched_by: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        now = datetime.now(timezone.utc)
        if labels_printed:
            record.labels_printed = True
            record.labels_printed_at = now
        if linked_order_opened:
            record.linked_order_opened = True
            record.linked_order_opened_at = now
        can_auto_touch = (
            bool(record.linked_order_id)
            and str(record.extraction_status or "").lower() != "failed"
            and bool(record.labels_printed)
            and bool(record.linked_order_opened)
        )
        if can_auto_touch and not record.touched:
            record.touched = True
            record.touched_at = now
            if touched_by:
                record.touched_by = str(touched_by)[:120]
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


class OrderEditConflict(ValueError):
    pass


def change_order_number(order_id: int, *, order_number: str, expected_updated_at: str) -> Dict[str, Any]:
    """Change the saved reference in place, alongside a single activity entry."""
    new_number = normalize_order_number(order_number)
    if not new_number or any(ord(char) < 32 or ord(char) == 127 for char in order_number):
        raise ValueError("Enter a valid order number.")

    with atomic_workflow() as session:
        order = session.get(Order, order_id)
        if not order:
            raise LookupError("Order not found.")
        status = normalize_order_status(order.status)
        if status not in APPROVABLE_STATUSES:
            raise OrderEditConflict("Only Draft or Reviewed orders can be edited.")
        if utc_isoformat(order.updated_at or order.created_at) != expected_updated_at:
            raise OrderEditConflict("This order changed. Reopen it from Orders and try again.")
        if not order.rows:
            raise OrderEditConflict("This order has no extracted items.")

        previous_numbers = sorted({row.order_number or "" for row in order.rows})
        count = len(order.rows)
        if previous_numbers != [new_number] or order.order_numbers != [new_number]:
            for row in order.rows:
                row.order_number = new_number
            order.order_numbers = [new_number]
            order.updated_at = datetime.now(timezone.utc)
            previous_label = ", ".join(number or "(blank)" for number in previous_numbers)
            entries = "entry" if count == 1 else "entries"
            _record_status_event(
                session,
                order_id=order.id,
                from_status=status,
                to_status=status,
                note=f"{previous_label} → {new_number} · {count} {entries}",
                reason="order_number_changed",
                allow_same_status=True,
            )
            session.flush()

        return {
            "order_numbers": order.order_numbers,
            "updated_at": utc_isoformat(order.updated_at or order.created_at),
            "status_history": _serialize_status_events(order.status_events),
            "affected_count": count,
        }


def update_order_rows(
    order_id: int,
    rows: List[Dict[str, Any]],
    *,
    status: Optional[str] = None,
    notes: Optional[str] = None,
    client_name: Optional[str] = None,
    expected_updated_at: Optional[str] = None,
) -> Dict[str, Any]:
    totals = _compute_totals(rows)
    normalized_client_name = _normalize_client_name(client_name)
    session_context = atomic_workflow() if expected_updated_at is not None else get_session()
    with session_context as session:
        order = session.get(Order, order_id)
        if not order:
            raise ValueError(f"Order {order_id} not found")
        if expected_updated_at is not None and utc_isoformat(order.updated_at or order.created_at) != expected_updated_at:
            raise OrderEditConflict("This order changed. Reopen it from Orders before approving.")

        session.execute(delete(OrderRow).where(OrderRow.order_id == order_id))
        for row in rows:
            session.add(
                OrderRow(
                    order_id=order.id,
                    order_number=row.get("order_number", ""),
                    type=row.get("type") or "",
                    dimension=row.get("dimension") or "",
                    position=row.get("position") or "",
                    quantity=int(row.get("quantity") or 0),
                    area=float(row.get("area") or 0.0),
                )
            )

        order.units_total = totals["units"]
        order.area_total = totals["area"]
        order.order_numbers = totals["order_numbers"]
        if normalized_client_name and not _normalize_client_name(order.client_name):
            order.client_name = normalized_client_name
        if normalized_client_name and not _normalize_client_name(order.client_hint):
            order.client_hint = normalized_client_name
        if status:
            next_status = normalize_order_status(status, default=normalize_order_status(order.status))
            previous_status = normalize_order_status(order.status)
            order.status = next_status
            if previous_status != next_status:
                _record_status_event(
                    session,
                    order_id=order.id,
                    from_status=previous_status,
                    to_status=next_status,
                    note=notes,
                    reason="manual_update",
                )
        if notes is not None:
            order.notes = notes
        order.updated_at = datetime.now(timezone.utc)

        session.flush()
        return _serialize_order(order, include_rows=True)


def _normalize_manual_status(status: Any, default: str = "draft") -> str:
    normalized = str(status or "").strip().lower()
    return normalized if normalized in MANUAL_ORDER_STATUSES else default


MANUAL_FORMAT_STANDARD = "standard"
MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX = "client_positions_red_index"
MANUAL_ORDER_FORMATS = {
    MANUAL_FORMAT_STANDARD,
    MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX,
}


def _normalize_manual_format(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    return (
        normalized
        if normalized in MANUAL_ORDER_FORMATS
        else MANUAL_FORMAT_STANDARD
    )


def _compose_manual_position(client_position: Any, index_number: Any) -> str:
    client = str(client_position or "").strip()
    index = "" if index_number in (None, "") else str(int(index_number))
    return " ".join(part for part in (client, index) if part).strip()


def _duplicate_manual_index_numbers(rows: Sequence[Dict[str, Any]]) -> List[int]:
    seen: set[int] = set()
    duplicates: set[int] = set()
    for row in rows:
        raw = row.get("index_number")
        if raw in (None, ""):
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


def _manual_area(width_mm: Any, height_mm: Any, quantity: Any) -> float:
    return round(float(width_mm) * float(height_mm) * int(quantity) / 1_000_000, 3)


def _normalize_manual_glass_type(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _remember_manual_glass_type(session: Session, glass_type: str) -> None:
    normalized = _normalize_manual_glass_type(glass_type)
    if not normalized:
        return
    now = datetime.now(timezone.utc)
    statement = sqlite_insert(ManualGlassType).values(
        name=glass_type.strip(),
        normalized_name=normalized,
        usage_count=1,
        created_at=now,
        updated_at=now,
    )
    statement = statement.on_conflict_do_update(
        index_elements=[ManualGlassType.normalized_name],
        set_={
            "name": glass_type.strip(),
            "usage_count": ManualGlassType.usage_count + 1,
            "updated_at": now,
        },
    )
    session.execute(statement)


def backfill_manual_glass_types() -> int:
    with get_session() as session:
        existing = set(
            session.execute(select(ManualGlassType.normalized_name)).scalars().all()
        )
        values = session.execute(
            select(ManualOrderRow.glass_type)
            .where(func.trim(ManualOrderRow.glass_type) != "")
            .order_by(ManualOrderRow.id.asc())
        ).scalars().all()
        added = 0
        for value in values:
            name = str(value or "").strip()
            normalized = _normalize_manual_glass_type(name)
            if not normalized or normalized in existing:
                continue
            session.add(
                ManualGlassType(
                    name=name,
                    normalized_name=normalized,
                    usage_count=1,
                )
            )
            existing.add(normalized)
            added += 1
        return added


def list_manual_glass_types(
    *,
    query: Optional[str] = None,
    limit: int = 100,
) -> List[str]:
    safe_limit = max(1, min(int(limit or 100), 250))
    with SessionLocal() as session:
        statement = select(ManualGlassType).order_by(
            ManualGlassType.updated_at.desc(),
            ManualGlassType.usage_count.desc(),
            ManualGlassType.name.asc(),
        ).limit(safe_limit)
        if query:
            statement = statement.where(
                func.lower(ManualGlassType.name).like(f"%{str(query).strip().lower()}%")
            )
        items = session.execute(statement).scalars().all()
        return [item.name for item in items]


def _normalize_manual_client(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _remember_manual_client(session: Session, client_name: str) -> None:
    normalized = _normalize_manual_client(client_name)
    if not normalized:
        return
    now = datetime.now(timezone.utc)
    statement = sqlite_insert(ManualClient).values(
        name=client_name.strip(),
        normalized_name=normalized,
        usage_count=1,
        created_at=now,
        updated_at=now,
    )
    statement = statement.on_conflict_do_update(
        index_elements=[ManualClient.normalized_name],
        set_={
            "name": client_name.strip(),
            "usage_count": ManualClient.usage_count + 1,
            "updated_at": now,
        },
    )
    session.execute(statement)


def backfill_manual_clients() -> int:
    with get_session() as session:
        existing = set(
            session.execute(select(ManualClient.normalized_name)).scalars().all()
        )
        values = session.execute(
            select(ManualOrder.client_name)
            .where(func.trim(ManualOrder.client_name) != "")
            .order_by(ManualOrder.id.asc())
        ).scalars().all()
        added = 0
        for value in values:
            name = str(value or "").strip()
            normalized = _normalize_manual_client(name)
            if not normalized or normalized in existing:
                continue
            session.add(
                ManualClient(
                    name=name,
                    normalized_name=normalized,
                    usage_count=1,
                )
            )
            existing.add(normalized)
            added += 1
        return added


def list_manual_clients(
    *,
    query: Optional[str] = None,
    limit: int = 100,
) -> List[str]:
    safe_limit = max(1, min(int(limit or 100), 250))
    with SessionLocal() as session:
        statement = select(ManualClient).order_by(
            ManualClient.updated_at.desc(),
            ManualClient.usage_count.desc(),
            ManualClient.name.asc(),
        ).limit(safe_limit)
        if query:
            statement = statement.where(
                func.lower(ManualClient.name).like(f"%{str(query).strip().lower()}%")
            )
        items = session.execute(statement).scalars().all()
        return [item.name for item in items]


def next_manual_order_number(order_date: str) -> str:
    text_value = str(order_date or "").strip()
    try:
        parsed_date = datetime.strptime(text_value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Order date must use YYYY-MM-DD format.") from exc
    prefix = f"L-{parsed_date:%y}"
    year_start = parsed_date.replace(month=1, day=1).strftime("%Y-%m-%d")
    next_year_start = parsed_date.replace(year=parsed_date.year + 1, month=1, day=1).strftime("%Y-%m-%d")
    with SessionLocal() as session:
        matching_numbers = set(
            str(value or "").strip()
            for value in session.execute(
                select(ManualOrder.order_number).where(
                    ManualOrder.order_number.like(f"{prefix}-%")
                )
            ).scalars().all()
        )
        yearly_order_count = int(
            session.execute(
                select(func.count(ManualOrder.id)).where(
                    ManualOrder.order_date >= year_start,
                    ManualOrder.order_date < next_year_start,
                )
            ).scalar() or 0
        )
    suffixes = [yearly_order_count]
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d{{4}})$")
    for value in matching_numbers:
        match = pattern.match(value)
        if match:
            suffixes.append(int(match.group(1)))
    candidate = max(suffixes) + 1
    while f"{prefix}-{candidate:04d}" in matching_numbers:
        candidate += 1
    return f"{prefix}-{candidate:04d}"


def get_manual_print_settings() -> Dict[str, Any]:
    with read_session() as session:
        record = session.get(ManualPrintSetting, 1)
        if not record or not record.config_json:
            return {}
        try:
            settings = json.loads(record.config_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return settings if isinstance(settings, dict) else {}


def save_manual_print_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(settings or {})
    with get_session() as session:
        record = session.get(ManualPrintSetting, 1)
        if not record:
            record = ManualPrintSetting(id=1)
            session.add(record)
        record.config_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        record.updated_at = datetime.now(timezone.utc)
        session.flush()
    return payload


def _serialize_manual_order(order: ManualOrder, *, include_rows: bool = True) -> Dict[str, Any]:
    rows = list(order.rows or [])
    total_quantity = sum(int(row.quantity or 0) for row in rows)
    total_area_m2 = round(sum(float(row.final_area_m2 or 0.0) for row in rows), 3)
    data: Dict[str, Any] = {
        "id": order.id,
        "client_name": order.client_name,
        "order_number": order.order_number,
        "order_date": order.order_date,
        "notes": order.notes or "",
        "status": _normalize_manual_status(order.status),
        "source": "manual",
        "manual_format": _normalize_manual_format(order.manual_format),
        "raw_values": json.loads(order.raw_values_json) if order.raw_values_json else None,
        "created_at": utc_isoformat(order.created_at),
        "updated_at": utc_isoformat(order.updated_at or order.created_at),
        "row_count": len(rows),
        "total_quantity": total_quantity,
        "total_area_m2": total_area_m2,
    }
    if include_rows:
        data["rows"] = [
            {
                "id": row.id,
                "manual_order_id": row.manual_order_id,
                "position": row.position or "",
                "section": row.section or "",
                "client_position": row.client_position or "",
                "index_number": row.index_number,
                "glass_type": row.glass_type,
                "width_mm": row.width_mm,
                "height_mm": row.height_mm,
                "quantity": row.quantity,
                "calculated_area_m2": row.calculated_area_m2,
                "area_override_m2": row.area_override_m2,
                "final_area_m2": row.final_area_m2,
                "notes": row.notes or "",
            }
            for row in rows
        ]
    return data


def _manual_row_values(row: Dict[str, Any], manual_format: str) -> Dict[str, Any]:
    width_mm = float(row.get("width_mm"))
    height_mm = float(row.get("height_mm"))
    quantity = int(row.get("quantity"))
    if width_mm <= 0 or height_mm <= 0 or quantity <= 0:
        raise ValueError("Width, height, and quantity must be greater than zero.")
    glass_type = str(row.get("glass_type") or "").strip()
    if not glass_type:
        raise ValueError("Glass type is required for every row.")
    calculated_area = _manual_area(width_mm, height_mm, quantity)
    override_raw = row.get("area_override_m2")
    area_override = None if override_raw in (None, "") else round(float(override_raw), 3)
    if area_override is not None and area_override < 0:
        raise ValueError("Area override cannot be negative.")
    section = str(row.get("section") or "").strip()
    client_position = str(row.get("client_position") or "").strip()
    index_number: Optional[int] = None
    position = str(row.get("position") or "").strip()
    if manual_format == MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX:
        raw_index = row.get("index_number")
        if raw_index in (None, ""):
            raise ValueError("Red index is required for every row in this manual format.")
        numeric_index = float(raw_index)
        if not numeric_index.is_integer() or numeric_index <= 0:
            raise ValueError("Red index must be a positive integer.")
        index_number = int(numeric_index)
        position = _compose_manual_position(client_position, index_number)
    return dict(
        position=position, section=section or None, client_position=client_position or None,
        index_number=index_number, glass_type=glass_type, width_mm=width_mm, height_mm=height_mm,
        quantity=quantity, calculated_area_m2=calculated_area, area_override_m2=area_override,
        final_area_m2=area_override if area_override is not None else calculated_area,
        notes=str(row.get("notes") or "").strip() or None,
    )


def _replace_manual_order_rows(session: Session, order: ManualOrder, rows: Sequence[Dict[str, Any]]) -> None:
    order.rows.clear()
    session.flush()
    manual_format = _normalize_manual_format(order.manual_format)
    for row in rows:
        values = _manual_row_values(row, manual_format)
        _remember_manual_glass_type(session, values["glass_type"])
        order.rows.append(ManualOrderRow(**values))


def edit_manual_order_rows(order_id: int, changes: Dict[int, Dict[str, Any]], append_rows: Sequence[Dict[str, Any]]) -> None:
    """Apply validated changes in place inside the caller's version-checked workflow."""
    aliases = {"red_index": "index_number", "row_notes": "notes"}
    with get_session() as session:
        order = session.get(ManualOrder, order_id)
        manual_format = _normalize_manual_format(order.manual_format)
        raw = json.loads(order.raw_values_json) if order.raw_values_json else None
        raw_rows = raw.get("rows") if isinstance(raw, dict) else None
        have_raw_rows = isinstance(raw_rows, list) and len(raw_rows) == len(order.rows) and all(
            isinstance(row, dict) for row in raw_rows
        )

        for index, row in enumerate(order.rows):
            edit = changes.get(row.id)
            if edit is None:
                continue
            fields = {aliases.get(key, key): value for key, value in edit.items()}
            saved = {key: getattr(row, key) for key in (
                "position", "section", "client_position", "index_number", "glass_type", "width_mm",
                "height_mm", "quantity", "area_override_m2", "notes",
            )}
            values = _manual_row_values({**saved, **fields}, manual_format)
            changed_fields = set(fields)
            if changed_fields & {"client_position", "index_number"} and manual_format == MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX:
                changed_fields.add("position")
            if changed_fields & {"width_mm", "height_mm", "quantity", "area_override_m2"}:
                changed_fields.update(("calculated_area_m2", "final_area_m2"))
            if values["glass_type"] != row.glass_type:
                _remember_manual_glass_type(session, values["glass_type"])
            for key in changed_fields:
                setattr(row, key, values[key])
            if have_raw_rows:
                raw_rows[index].update(edit)

        for row in append_rows:
            values = _manual_row_values({aliases.get(key, key): value for key, value in row.items()}, manual_format)
            _remember_manual_glass_type(session, values["glass_type"])
            order.rows.append(ManualOrderRow(**values))

        if have_raw_rows:
            raw_rows.extend(append_rows)
            order.raw_values_json = json.dumps(raw, ensure_ascii=False)
        order.updated_at = datetime.now(timezone.utc)


def manual_order_number_exists(order_number: str, *, exclude_id: Optional[int] = None) -> bool:
    normalized = str(order_number or "").strip().lower()
    if not normalized:
        return False
    with read_session() as session:
        statement = select(func.count()).select_from(ManualOrder).where(
            func.lower(func.trim(ManualOrder.order_number)) == normalized
        )
        if exclude_id is not None:
            statement = statement.where(ManualOrder.id != int(exclude_id))
        return bool(session.scalar(statement) or 0)


def create_manual_order(payload: Dict[str, Any]) -> Dict[str, Any]:
    rows = list(payload.get("rows") or [])
    if not rows:
        raise ValueError("At least one manual order row is required.")
    client_name = str(payload.get("client_name") or "").strip()
    order_number = str(payload.get("order_number") or "").strip()
    order_date = str(payload.get("order_date") or "").strip()
    if not client_name or not order_number or not order_date:
        raise ValueError("Client name, order number, and order date are required.")
    duplicate_warning = manual_order_number_exists(order_number)
    manual_format = _normalize_manual_format(payload.get("manual_format"))
    duplicate_index_numbers = (
        _duplicate_manual_index_numbers(rows)
        if manual_format == MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX
        else []
    )
    with get_session() as session:
        order = ManualOrder(
            id=_reserve_order_id(session, ManualOrderId),
            client_name=client_name,
            order_number=order_number,
            order_date=order_date,
            notes=str(payload.get("notes") or "").strip() or None,
            status=_normalize_manual_status(payload.get("status")),
            source="manual",
            manual_format=manual_format,
            raw_values_json=json.dumps(payload["raw_values"], ensure_ascii=False) if payload.get("raw_values") else None,
        )
        session.add(order)
        _remember_manual_client(session, client_name)
        _replace_manual_order_rows(session, order, rows)
        session.flush()
        data = _serialize_manual_order(order)
        data["duplicate_warning"] = duplicate_warning
        data["duplicate_index_numbers"] = duplicate_index_numbers
        return data


def list_manual_orders(
    *,
    query: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    safe_limit = max(1, min(int(limit or 100), 200))
    safe_offset = max(0, int(offset or 0))
    with SessionLocal() as session:
        statement = (
            select(ManualOrder)
            .options(selectinload(ManualOrder.rows))
            .order_by(ManualOrder.updated_at.desc(), ManualOrder.id.desc())
            .offset(safe_offset)
            .limit(safe_limit)
        )
        if query:
            term = f"%{str(query).strip().lower()}%"
            statement = statement.where(
                func.lower(ManualOrder.order_number).like(term)
                | func.lower(ManualOrder.client_name).like(term)
            )
        if status:
            normalized_status = _normalize_manual_status(status, default="")
            if not normalized_status:
                raise ValueError(
                    f"Invalid manual order status '{status}'. Allowed: {', '.join(MANUAL_ORDER_STATUSES)}"
                )
            statement = statement.where(func.lower(ManualOrder.status) == normalized_status)
        orders = session.execute(statement).scalars().all()
        return [_serialize_manual_order(order, include_rows=False) for order in orders]


def get_manual_order(order_id: int) -> Optional[Dict[str, Any]]:
    with read_session() as session:
        statement = (
            select(ManualOrder)
            .where(ManualOrder.id == int(order_id))
            .options(selectinload(ManualOrder.rows))
        )
        order = session.execute(statement).scalar_one_or_none()
        return _serialize_manual_order(order) if order else None


def update_manual_order(order_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    rows = list(payload.get("rows") or [])
    if not rows:
        raise ValueError("At least one manual order row is required.")
    client_name = str(payload.get("client_name") or "").strip()
    order_number = str(payload.get("order_number") or "").strip()
    order_date = str(payload.get("order_date") or "").strip()
    if not client_name or not order_number or not order_date:
        raise ValueError("Client name, order number, and order date are required.")
    duplicate_warning = manual_order_number_exists(order_number, exclude_id=order_id)
    manual_format = _normalize_manual_format(payload.get("manual_format"))
    duplicate_index_numbers = (
        _duplicate_manual_index_numbers(rows)
        if manual_format == MANUAL_FORMAT_CLIENT_POSITIONS_RED_INDEX
        else []
    )
    with get_session() as session:
        order = session.get(ManualOrder, int(order_id))
        if not order:
            raise ValueError(f"Manual order {order_id} not found")
        order.client_name = client_name
        order.order_number = order_number
        order.order_date = order_date
        order.notes = str(payload.get("notes") or "").strip() or None
        order.status = _normalize_manual_status(payload.get("status"), default=order.status)
        order.source = "manual"
        order.manual_format = manual_format
        order.raw_values_json = json.dumps(payload["raw_values"], ensure_ascii=False) if payload.get("raw_values") else None
        order.updated_at = datetime.now(timezone.utc)
        _remember_manual_client(session, client_name)
        _replace_manual_order_rows(session, order, rows)
        session.flush()
        data = _serialize_manual_order(order)
        data["duplicate_warning"] = duplicate_warning
        data["duplicate_index_numbers"] = duplicate_index_numbers
        return data


def duplicate_manual_order(order_id: int) -> Dict[str, Any]:
    original = get_manual_order(order_id)
    if not original:
        raise ValueError(f"Manual order {order_id} not found")
    copy_number = next_manual_order_number(original["order_date"])
    return create_manual_order(
        {
            "client_name": original["client_name"],
            "order_number": copy_number,
            "order_date": original["order_date"],
            "notes": original.get("notes") or "",
            "status": "draft",
            "manual_format": original.get("manual_format") or MANUAL_FORMAT_STANDARD,
            "rows": [
                {
                    "position": row.get("position") or "",
                    "section": row.get("section") or "",
                    "client_position": row.get("client_position") or "",
                    "index_number": row.get("index_number"),
                    "glass_type": row.get("glass_type") or "",
                    "width_mm": row.get("width_mm"),
                    "height_mm": row.get("height_mm"),
                    "quantity": row.get("quantity"),
                    "area_override_m2": row.get("area_override_m2"),
                    "notes": row.get("notes") or "",
                }
                for row in original.get("rows") or []
            ],
        }
    )


def delete_manual_order(order_id: int) -> bool:
    with get_session() as session:
        order = session.get(ManualOrder, int(order_id))
        if not order:
            return False
        session.delete(order)
        return True


def update_manual_order_status(order_id: int, *, status: str) -> Dict[str, Any]:
    """Consequential workflow transitions never replace the saved rows."""
    with get_session() as session:
        order = session.get(ManualOrder, order_id)
        if not order:
            raise ValueError("Manual order not found")
        allowed = {"draft": {"approved"}, "approved": {"processing"}, "processing": {"finished"}}
        if status not in allowed.get(order.status, set()):
            raise ValueError("Invalid manual order transition")
        order.status = status
        order.updated_at = datetime.now(timezone.utc)
        session.flush()
        return _serialize_manual_order(order)


def send_manual_order_to_processing(order_id: int) -> Dict[str, Any]:
    with get_session() as session:
        statement = (
            select(ManualOrder)
            .where(ManualOrder.id == int(order_id))
            .options(selectinload(ManualOrder.rows))
        )
        order = session.execute(statement).scalar_one_or_none()
        if not order:
            raise ValueError(f"Manual order {order_id} not found")
        current_status = _normalize_manual_status(order.status)
        if current_status not in {"approved", "processing"}:
            raise ValueError("Only approved manual orders can be sent to Processing.")
        if current_status != "processing":
            order.status = "processing"
            order.updated_at = datetime.now(timezone.utc)
        session.flush()
        return {
            "manual_order_id": order.id,
            "client_name": order.client_name,
            "order_number": order.order_number,
            "order_date": order.order_date,
            "status": "processing",
            "source": "manual",
            "manual_format": _normalize_manual_format(order.manual_format),
            "rows": [
                {
                    "position": row.position or "",
                    "section": row.section or "",
                    "client_position": row.client_position or "",
                    "index_number": row.index_number,
                    "manual_format": _normalize_manual_format(order.manual_format),
                    "glass_type": row.glass_type,
                    "type": row.glass_type,
                    "width_mm": row.width_mm,
                    "height_mm": row.height_mm,
                    "dimension": f"{row.width_mm:g}x{row.height_mm:g}",
                    "quantity": row.quantity,
                    "calculated_area_m2": row.calculated_area_m2,
                    "area_override_m2": row.area_override_m2,
                    "final_area_m2": row.final_area_m2,
                    "area": row.final_area_m2,
                    "notes": row.notes or "",
                    "source": "manual",
                }
                for row in order.rows
            ],
        }


def get_orders(
    query: Optional[str] = None,
    status: Optional[str] = None,
    client: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    approved_only: bool = False,
    year: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    limit = max(1, min(limit or 50, 200))
    offset = max(offset or 0, 0)

    now_year = current_platform_year()
    year_text = (str(year).strip().lower() if year is not None else "")
    if not year_text:
        filter_year: Optional[int] = now_year
    elif year_text == "all":
        filter_year = None
    elif year_text.isdigit() and len(year_text) == 4:
        filter_year = int(year_text)
    else:
        raise ValueError("Invalid year. Use YYYY or 'all'.")

    from_dt: Optional[datetime] = None
    to_dt: Optional[datetime] = None
    if date_from:
        try:
            from_dt = parse_platform_filter_datetime(str(date_from))
        except ValueError as exc:
            raise ValueError("Invalid date_from. Use ISO date like YYYY-MM-DD.") from exc
    if date_to:
        try:
            to_dt = parse_platform_filter_datetime(
                str(date_to),
                end_exclusive=len(str(date_to).strip()) == 10,
            )
        except ValueError as exc:
            raise ValueError("Invalid date_to. Use ISO date like YYYY-MM-DD.") from exc

    with SessionLocal() as session:
        stmt = select(Order).order_by(Order.created_at.desc(), Order.id.desc()).offset(offset).limit(limit)
        if query:
            like_term = f"%{query.lower()}%"
            stmt = stmt.where(
                func.lower(Order.order_numbers_raw).like(like_term)
                | func.lower(func.coalesce(Order.client_name, "")).like(like_term)
                | func.lower(func.coalesce(Order.client_hint, "")).like(like_term)
            )
        if client:
            client_like = f"%{str(client).strip().lower()}%"
            stmt = stmt.where(
                func.lower(func.coalesce(Order.client_name, "")).like(client_like)
                | func.lower(func.coalesce(Order.client_hint, "")).like(client_like)
            )
        if status:
            normalized_status = normalize_order_status(status, default="")
            if not normalized_status:
                raise ValueError(
                    f"Invalid status '{status}'. Allowed: {', '.join(ORDER_STATUS_SEQUENCE)}"
                )
            stmt = stmt.where(func.lower(Order.status) == normalized_status)
        elif approved_only:
            stmt = stmt.where(func.lower(Order.status) == "approved")
        if filter_year is not None:
            start, end = platform_year_utc_bounds(filter_year)
            stmt = stmt.where(Order.created_at >= start).where(Order.created_at < end)
        if from_dt is not None:
            stmt = stmt.where(Order.created_at >= from_dt)
        if to_dt is not None:
            stmt = stmt.where(Order.created_at < to_dt)
        priced = select(PricedPDF.id).where(
            PricedPDF.order_id == Order.id, PricedPDF.saved.is_not(None)
        ).exists()
        return [
            dict(_serialize_order(order, include_rows=False), has_priced_pdf=has_pdf)
            for order, has_pdf in session.execute(stmt.add_columns(priced))
        ]


def get_analysis_orders(
    statuses: Sequence[str] = PROCESSING_ELIGIBLE_STATUSES,
) -> List[Dict[str, Any]]:
    normalized_statuses = {
        normalize_order_status(status, default="")
        for status in statuses
        if normalize_order_status(status, default="")
    }
    if not normalized_statuses:
        return []
    with SessionLocal() as session:
        statement = (
            select(Order)
            .where(func.lower(Order.status).in_(sorted(normalized_statuses)))
            .options(selectinload(Order.rows))
            .order_by(Order.created_at.asc(), Order.id.asc())
        )
        orders = session.execute(statement).scalars().all()
        return [
            {
                "id": order.id,
                "created_at": utc_isoformat(order.created_at),
                "status": normalize_order_status(order.status),
                "client": _normalize_client_name(
                    order.client_name,
                    order.client_hint,
                )
                or "—",
                "order_numbers": order.order_numbers,
                "rows": [
                    {
                        "type": row.type,
                        "dimension": row.dimension,
                        "quantity": row.quantity,
                        "area": row.area,
                    }
                    for row in order.rows
                ],
            }
            for order in orders
        ]


def get_orders_by_identifiers(identifiers: Sequence[str]) -> List[Dict[str, Any]]:
    cleaned: List[str] = []
    for ident in identifiers:
        if ident is None:
            continue
        value = str(ident).strip()
        if value:
            cleaned.append(value)
    if not cleaned:
        return []

    normalized = [normalize_order_number(value) for value in cleaned]
    numeric_ids = {int(value) for value in normalized if value.isdigit()}
    order_numbers = [value for value in normalized if value and not value.isdigit()]

    with SessionLocal() as session:
        stmt = select(Order).order_by(Order.created_at.desc())
        filters = []
        if numeric_ids:
            filters.append(Order.id.in_(numeric_ids))
        if order_numbers:
            for number in order_numbers:
                filters.append(func.lower(Order.order_numbers_raw).like(f"%{number.lower()}%"))
        if filters:
            stmt = stmt.where(or_(*filters))
        orders = session.execute(stmt).scalars().unique().all()
        for order in orders:
            _ = order.rows
        return [_serialize_order(order, include_rows=True) for order in orders]


def get_order_with_extraction(order_id: int) -> Optional[Dict[str, Any]]:
    with read_session() as session:
        order = session.get(Order, order_id)
        if not order:
            return None
        _ = order.rows
        _ = order.extraction
        _ = order.status_events
        data = _serialize_order(order, include_rows=True)
        data["extraction"] = _serialize_extraction(order.extraction)
        data["status_history"] = _serialize_status_events(order.status_events or [])
        return data


def list_telegram_files(
    *,
    status: Optional[str] = None,
    query: Optional[str] = None,
    touched: Optional[bool] = False,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    normalized_status = (status or "").strip().lower()
    search = (query or "").strip().lower()
    safe_limit = max(1, min(int(limit or 100), 250))
    with get_session() as session:
        statement = select(TelegramFile)
        statement = statement.where(TelegramFile.deleted.is_(False))
        if touched is not None:
            statement = statement.where(TelegramFile.touched.is_(bool(touched)))
        if normalized_status:
            statement = statement.where(TelegramFile.extraction_status == normalized_status)
        if search:
            pattern = f"%{search}%"
            statement = statement.where(
                or_(
                    func.lower(TelegramFile.original_filename).like(pattern),
                    func.lower(TelegramFile.telegram_sender_name).like(pattern),
                    func.lower(TelegramFile.telegram_chat_id).like(pattern),
                )
            )
        statement = statement.order_by(TelegramFile.received_at.desc(), TelegramFile.id.desc()).limit(safe_limit).offset(max(0, offset))
        records = session.execute(
            statement
        ).scalars().all()
        order_ids = [record.linked_order_id for record in records if record.linked_order_id]
        orders_by_id: Dict[int, Order] = {}
        if order_ids:
            linked_orders = session.execute(select(Order).where(Order.id.in_(order_ids))).scalars().all()
            orders_by_id = {order.id: order for order in linked_orders}
        serialized = [_serialize_telegram_file(record, orders_by_id.get(record.linked_order_id or 0)) for record in records]
    return serialized


def count_untouched_telegram_files() -> int:
    with get_session() as session:
        return int(session.scalar(select(func.count()).select_from(TelegramFile).where(TelegramFile.deleted.is_(False), TelegramFile.touched.is_(False))) or 0)


def get_telegram_file_counts() -> Dict[str, int]:
    with get_session() as session:
        active_filter = TelegramFile.deleted.is_(False)
        untouched = int(session.scalar(select(func.count()).select_from(TelegramFile).where(active_filter, TelegramFile.touched.is_(False))) or 0)
        queued = int(session.scalar(select(func.count()).select_from(TelegramFile).where(active_filter, TelegramFile.extraction_status.in_(("download_queued", "queued", "received")))) or 0)
        processing = int(session.scalar(select(func.count()).select_from(TelegramFile).where(active_filter, TelegramFile.extraction_status.in_(("downloading", "processing")))) or 0)
        failed = int(session.scalar(select(func.count()).select_from(TelegramFile).where(active_filter, TelegramFile.extraction_status == "failed")) or 0)
        return {
            "untouched_count": untouched,
            "queued_count": queued,
            "processing_count": processing,
            "failed_count": failed,
        }


def find_telegram_file_record(
    *,
    telegram_chat_id: Optional[Any] = None,
    telegram_message_id: Optional[Any] = None,
    telegram_file_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    chat_value = str(telegram_chat_id) if telegram_chat_id is not None else None
    message_value = str(telegram_message_id) if telegram_message_id is not None else None
    file_value = str(telegram_file_id) if telegram_file_id else None
    with get_session() as session:
        query = select(TelegramFile)
        if chat_value is not None and message_value is not None:
            query = query.where(
                TelegramFile.telegram_chat_id == chat_value,
                TelegramFile.telegram_message_id == message_value,
            )
            if file_value:
                query = query.where(or_(TelegramFile.telegram_file_id == file_value, TelegramFile.telegram_file_id.is_(None)))
        elif file_value:
            query = query.where(TelegramFile.telegram_file_id == file_value)
        else:
            return None
        record = session.execute(query.order_by(TelegramFile.id.desc()).limit(1)).scalar_one_or_none()
        if not record:
            return None
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def find_telegram_file_by_sha256(file_sha256: Optional[str], *, exclude_file_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    digest = str(file_sha256 or "").strip().lower()
    if not digest:
        return None
    with get_session() as session:
        query = select(TelegramFile).where(
            TelegramFile.deleted.is_(False),
            TelegramFile.file_sha256 == digest,
        )
        if exclude_file_id is not None:
            query = query.where(TelegramFile.id != int(exclude_file_id))
        record = session.execute(query.order_by(TelegramFile.received_at.asc(), TelegramFile.id.asc()).limit(1)).scalar_one_or_none()
        if not record:
            return None
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def find_possible_duplicate_order(
    *,
    order_number: Optional[str],
    client_name: Optional[str],
    total_units: Optional[int],
    total_area: Optional[float],
    recent_after: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    normalized_order = normalize_order_number(order_number or "")
    normalized_client = _normalize_client_name(client_name)
    if not normalized_order or not normalized_client:
        return None
    try:
        units_value = int(total_units or 0)
        area_value = round(float(total_area or 0.0), 3)
    except Exception:
        return None
    if units_value <= 0 or area_value <= 0:
        return None

    with get_session() as session:
        query = select(Order).join(TelegramFile, TelegramFile.linked_order_id == Order.id).where(
            TelegramFile.deleted.is_(False),
            Order.units_total == units_value,
            func.abs(Order.area_total - area_value) <= 0.05,
            func.lower(func.coalesce(Order.client_name, "")) == normalized_client.lower(),
            func.lower(Order.order_numbers_raw).like(f"%{normalized_order.lower()}%"),
        )
        if recent_after is not None:
            query = query.where(TelegramFile.received_at >= recent_after)
        order = session.execute(query.order_by(TelegramFile.received_at.desc(), Order.created_at.desc(), Order.id.desc()).limit(1)).scalar_one_or_none()
        if not order:
            return None
        _ = order.rows
        return _serialize_order(order, include_rows=True)


def list_unfinished_telegram_file_ids(*, stale_processing_before: datetime) -> List[int]:
    with get_session() as session:
        records = session.execute(
            select(TelegramFile.id).where(
                TelegramFile.deleted.is_(False),
                or_(
                    TelegramFile.extraction_status == "download_queued",
                    TelegramFile.extraction_status == "queued",
                    TelegramFile.extraction_status == "received",
                    (
                        TelegramFile.telegram_update_id.is_not(None)
                        & TelegramFile.extraction_status.in_(
                            (
                                "extracted",
                                "duplicate",
                                "failed",
                                "too_large",
                                "unsupported",
                                "missing_file_id",
                            )
                        )
                        & TelegramFile.outcome_reply_sent_at.is_(None)
                    ),
                    (
                        (TelegramFile.extraction_status == "downloading")
                        & (
                            (TelegramFile.download_started_at.is_(None))
                            | (TelegramFile.download_started_at < stale_processing_before)
                        )
                    ),
                    (
                        (TelegramFile.extraction_status == "processing")
                        & (
                            (TelegramFile.processing_started_at.is_(None))
                            | (TelegramFile.processing_started_at < stale_processing_before)
                        )
                    ),
                )
            ).order_by(TelegramFile.queued_at.asc(), TelegramFile.received_at.asc(), TelegramFile.id.asc())
        ).all()
        return [int(row[0]) for row in records]


def get_telegram_file(file_id: int) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(TelegramFile, int(file_id))
        if not record:
            return None
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_telegram_file(record, linked_order)


def create_whatsapp_file_record(
    *,
    wa_message_id: str,
    sender: str,
    timestamp: Optional[Any],
    media_id: str,
    filename: str,
    mime_type: str,
    media_sha256: Optional[str] = None,
    file_size: int = 0,
    local_path: Optional[str] = None,
    status: str = "pending",
    error_message: Optional[str] = None,
    raw_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    message_id = str(wa_message_id or "").strip()
    if not message_id:
        raise ValueError("wa_message_id is required")
    metadata_json = json.dumps(raw_metadata, ensure_ascii=False, sort_keys=True) if isinstance(raw_metadata, dict) else None
    with get_session() as session:
        existing = session.execute(
            select(WhatsAppFile).where(WhatsAppFile.wa_message_id == message_id).limit(1)
        ).scalar_one_or_none()
        if existing:
            linked_order = session.get(Order, existing.linked_order_id) if existing.linked_order_id else None
            return _serialize_whatsapp_file(existing, linked_order)
        record = WhatsAppFile(
            wa_message_id=message_id,
            source="whatsapp",
            sender=str(sender or "").strip() or "unknown",
            timestamp=str(timestamp) if timestamp is not None else None,
            media_id=str(media_id or "").strip(),
            filename=str(filename or "whatsapp-document.pdf").strip() or "whatsapp-document.pdf",
            mime_type=str(mime_type or "application/octet-stream").strip().lower(),
            media_sha256=str(media_sha256).strip() if media_sha256 else None,
            file_size=int(file_size or 0),
            local_path=str(local_path) if local_path else None,
            status=str(status or "pending").strip().lower() or "pending",
            error_message=str(error_message).strip()[:1000] if error_message else None,
            raw_metadata=metadata_json,
            touched=False,
            deleted=False,
        )
        session.add(record)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
            with get_session() as retry_session:
                existing_retry = retry_session.execute(
                    select(WhatsAppFile).where(WhatsAppFile.wa_message_id == message_id).limit(1)
                ).scalar_one()
                linked_order = retry_session.get(Order, existing_retry.linked_order_id) if existing_retry.linked_order_id else None
                return _serialize_whatsapp_file(existing_retry, linked_order)
        return _serialize_whatsapp_file(record)


def update_whatsapp_file_record(
    file_id: int,
    *,
    status: Optional[str] = None,
    local_path: Optional[str] = None,
    filename: Optional[str] = None,
    mime_type: Optional[str] = None,
    file_size: Optional[int] = None,
    error_message: Optional[str] = None,
    clear_error: bool = False,
    linked_order_id: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(WhatsAppFile, int(file_id))
        if not record:
            return None
        if status is not None:
            record.status = str(status or "pending").strip().lower() or "pending"
        if local_path is not None:
            record.local_path = str(local_path) if local_path else None
        if filename is not None:
            record.filename = str(filename or record.filename)
        if mime_type is not None:
            record.mime_type = str(mime_type or record.mime_type).lower()
        if file_size is not None:
            record.file_size = int(file_size or 0)
        if linked_order_id is not None:
            record.linked_order_id = int(linked_order_id)
        if clear_error:
            record.error_message = None
        elif error_message is not None:
            record.error_message = str(error_message).strip()[:1000] or None
        record.updated_at = datetime.now(timezone.utc)
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_whatsapp_file(record, linked_order)


def list_whatsapp_files(*, limit: int = 100, include_deleted: bool = False) -> List[Dict[str, Any]]:
    safe_limit = max(1, min(int(limit or 100), 250))
    with get_session() as session:
        statement = select(WhatsAppFile)
        if not include_deleted:
            statement = statement.where(WhatsAppFile.deleted.is_(False))
        records = session.execute(
            statement.order_by(WhatsAppFile.created_at.desc(), WhatsAppFile.id.desc()).limit(safe_limit)
        ).scalars().all()
        order_ids = [record.linked_order_id for record in records if record.linked_order_id]
        orders_by_id: Dict[int, Order] = {}
        if order_ids:
            linked_orders = session.execute(select(Order).where(Order.id.in_(order_ids))).scalars().all()
            orders_by_id = {order.id: order for order in linked_orders}
        return [_serialize_whatsapp_file(record, orders_by_id.get(record.linked_order_id or 0)) for record in records]


def get_whatsapp_file(file_id: int) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(WhatsAppFile, int(file_id))
        if not record:
            return None
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_whatsapp_file(record, linked_order)


def mark_whatsapp_file_deleted(file_id: int) -> Optional[Dict[str, Any]]:
    with get_session() as session:
        record = session.get(WhatsAppFile, int(file_id))
        if not record:
            return None
        if not record.deleted:
            record.deleted = True
            record.deleted_at = datetime.now(timezone.utc)
            record.updated_at = datetime.now(timezone.utc)
        session.flush()
        linked_order = session.get(Order, record.linked_order_id) if record.linked_order_id else None
        return _serialize_whatsapp_file(record, linked_order)


def delete_order(order_id: int) -> bool:
    with get_session() as session:
        order = session.get(Order, order_id)
        if not order:
            return False
        session.execute(delete(PricedPDF).where(PricedPDF.order_id == order_id))
        session.delete(order)
        return True


def update_order_status(
    order_id: int,
    *,
    status: str,
    note: Optional[str] = None,
    reason: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    target_status = normalize_order_status(status, default="")
    if not target_status:
        raise ValueError(f"Invalid status '{status}'. Allowed: {', '.join(ORDER_STATUS_SEQUENCE)}")
    with get_session() as session:
        order = session.get(Order, order_id)
        if not order:
            raise ValueError(f"Order {order_id} not found")
        current_status = normalize_order_status(order.status)
        if not force and not _can_transition_status(current_status, target_status):
            raise ValueError(f"Invalid status transition: {current_status} -> {target_status}")
        if current_status != target_status:
            order.status = target_status
            order.updated_at = datetime.now(timezone.utc)
            if note and target_status == "approved":
                order.notes = note
            _record_status_event(
                session,
                order_id=order.id,
                from_status=current_status,
                to_status=target_status,
                note=note,
                reason=reason or "status_update",
            )
        session.flush()
        _ = order.rows
        _ = order.status_events
        data = _serialize_order(order, include_rows=True)
        data["status_history"] = _serialize_status_events(order.status_events or [])
        return data


def reopen_order_for_correction(order_id: int, *, reason: str) -> Dict[str, Any]:
    """Snapshot an approved order and return it to Reviewed for correction."""

    normalized_reason = str(reason or "").strip()
    if len(normalized_reason) < 3:
        raise ValueError("A correction reason is required.")
    if len(normalized_reason) > 500:
        raise ValueError("Correction reason must be 500 characters or fewer.")

    with get_session() as session:
        order = session.get(Order, int(order_id))
        if not order:
            raise ValueError(f"Order {order_id} not found")

        current_status = normalize_order_status(order.status)
        if current_status != "approved":
            raise ValueError(
                "Only approved orders can be reopened for correction. "
                "Orders already in production, completed, or archived stay locked."
            )

        _ = order.rows
        approved_snapshot = _serialize_order(order, include_rows=True)
        latest_revision = session.execute(
            select(func.max(OrderRevision.revision_number)).where(OrderRevision.order_id == order.id)
        ).scalar_one_or_none()
        revision = OrderRevision(
            order_id=order.id,
            revision_number=int(latest_revision or 0) + 1,
            snapshot_json=json.dumps(approved_snapshot, ensure_ascii=False, sort_keys=True),
            reason=normalized_reason,
        )
        session.add(revision)

        order.status = "reviewed"
        order.updated_at = datetime.now(timezone.utc)
        _record_status_event(
            session,
            order_id=order.id,
            from_status=current_status,
            to_status="reviewed",
            note=normalized_reason,
            reason="correction_reopen",
        )
        session.flush()

        _ = order.status_events
        data = _serialize_order(order, include_rows=True)
        data["status_history"] = _serialize_status_events(order.status_events or [])
        data["reopen_revision"] = {
            "id": revision.id,
            "revision_number": revision.revision_number,
            "reason": revision.reason,
            "created_at": utc_isoformat(revision.created_at),
        }
        return data


def list_order_revisions(order_id: int, *, include_snapshot: bool = False) -> List[Dict[str, Any]]:
    """Return the immutable correction snapshots for one order."""

    with get_session() as session:
        revisions = session.execute(
            select(OrderRevision)
            .where(OrderRevision.order_id == int(order_id))
            .order_by(OrderRevision.revision_number.desc())
        ).scalars().all()
        result: List[Dict[str, Any]] = []
        for revision in revisions:
            item: Dict[str, Any] = {
                "id": revision.id,
                "order_id": revision.order_id,
                "revision_number": revision.revision_number,
                "reason": revision.reason,
                "created_at": utc_isoformat(revision.created_at),
            }
            if include_snapshot:
                try:
                    item["snapshot"] = json.loads(revision.snapshot_json)
                except (TypeError, json.JSONDecodeError):
                    item["snapshot"] = None
            result.append(item)
        return result


def get_all_rows_for_export(
    *,
    query: Optional[str] = None,
    status: Optional[str] = "approved",
    client: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    approved_only: bool = False,
    year: Optional[str] = None,
) -> List[Dict[str, Any]]:
    now_year = current_platform_year()
    year_text = (str(year).strip().lower() if year is not None else "")
    if not year_text:
        filter_year: Optional[int] = now_year
    elif year_text == "all":
        filter_year = None
    elif year_text.isdigit() and len(year_text) == 4:
        filter_year = int(year_text)
    else:
        raise ValueError("Invalid year. Use YYYY or 'all'.")

    from_dt: Optional[datetime] = None
    to_dt: Optional[datetime] = None
    if date_from:
        try:
            from_dt = parse_platform_filter_datetime(str(date_from))
        except ValueError as exc:
            raise ValueError("Invalid date_from. Use ISO date like YYYY-MM-DD.") from exc
    if date_to:
        try:
            to_dt = parse_platform_filter_datetime(
                str(date_to),
                end_exclusive=len(str(date_to).strip()) == 10,
            )
        except ValueError as exc:
            raise ValueError("Invalid date_to. Use ISO date like YYYY-MM-DD.") from exc

    with SessionLocal() as session:
        stmt = select(Order, OrderRow).join(OrderRow, Order.id == OrderRow.order_id)
        if status:
            normalized_status = normalize_order_status(status, default="")
            if not normalized_status:
                raise ValueError(
                    f"Invalid status '{status}'. Allowed: {', '.join(ORDER_STATUS_SEQUENCE)}"
                )
            stmt = stmt.where(func.lower(Order.status) == normalized_status)
        elif approved_only:
            stmt = stmt.where(func.lower(Order.status) == "approved")
        if query:
            like_term = f"%{query.lower()}%"
            stmt = stmt.where(
                func.lower(Order.order_numbers_raw).like(like_term)
                | func.lower(func.coalesce(Order.client_name, "")).like(like_term)
                | func.lower(func.coalesce(Order.client_hint, "")).like(like_term)
            )
        if client:
            client_like = f"%{str(client).strip().lower()}%"
            stmt = stmt.where(
                func.lower(func.coalesce(Order.client_name, "")).like(client_like)
                | func.lower(func.coalesce(Order.client_hint, "")).like(client_like)
            )
        if filter_year is not None:
            start, end = platform_year_utc_bounds(filter_year)
            stmt = stmt.where(Order.created_at >= start).where(Order.created_at < end)
        if from_dt is not None:
            stmt = stmt.where(Order.created_at >= from_dt)
        if to_dt is not None:
            stmt = stmt.where(Order.created_at < to_dt)
        stmt = stmt.order_by(Order.created_at.desc())
        result: List[Dict[str, Any]] = []
        for order, row in session.execute(stmt).all():
            client_name = _normalize_client_name(order.client_name, _client_name_from_extraction(order.extraction))
            result.append(
                {
                    "order_id": order.id,
                    "created_at": utc_isoformat(order.created_at),
                    "source": order.source,
                    "client_name": client_name,
                    "clientName": client_name,
                    "client": client_name or order.client_hint,
                    "client_hint": order.client_hint,
                    "order_numbers": order.order_numbers,
                    "units_total": order.units_total,
                    "area_total": order.area_total,
                    "row": {
                        "order_number": row.order_number,
                        "type": row.type,
                        "dimension": row.dimension,
                        "position": row.position,
                        "quantity": row.quantity,
                        "area": row.area,
                    },
                }
            )
        return result


def save_correction(
    *,
    before_json: str,
    after_json: str,
    prepared_text: str,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    signature = build_signature(prepared_text, [])
    pattern_hash = signature["pattern_hash"]
    with get_session() as session:
        correction = session.execute(
            select(Correction).where(Correction.pattern_hash == pattern_hash)
        ).scalar_one_or_none()

        if correction:
            correction.before_json = before_json
            correction.after_json = after_json
            correction.pattern_text = signature["pattern_text"]
            correction.notes = notes or correction.notes
            correction.hits += 1
            correction.last_used_at = datetime.now(timezone.utc)
        else:
            correction = Correction(
                pattern_hash=pattern_hash,
                pattern_text=signature["pattern_text"],
                before_json=before_json,
                after_json=after_json,
                notes=notes,
                hits=1,
                last_used_at=datetime.now(timezone.utc),
            )
            session.add(correction)

        session.flush()
        return {
            "id": correction.id,
            "pattern_hash": correction.pattern_hash,
            "hits": correction.hits,
        }


def find_similar_corrections(prepared_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    signature = build_signature(prepared_text or "")
    pattern_hash = signature["pattern_hash"]
    signature_tokens = set(signature["signature"].splitlines())

    with SessionLocal() as session:
        exact = session.execute(
            select(Correction).where(Correction.pattern_hash == pattern_hash)
        ).scalars().all()

        if len(exact) >= top_k:
            corrections = exact[:top_k]
        else:
            others = session.execute(select(Correction)).scalars().all()
            scored = []
            for corr in others:
                tokens = set((corr.pattern_text or "").splitlines())
                score = len(signature_tokens & tokens) + (corr.hits * 0.1)
                scored.append((score, corr))
            scored.sort(key=lambda item: item[0], reverse=True)
            corrections = exact + [item[1] for item in scored if item[1] not in exact]
            corrections = corrections[:top_k]

        output: List[Dict[str, Any]] = []
        for corr in corrections:
            output.append(
                {
                    "id": corr.id,
                    "pattern_hash": corr.pattern_hash,
                    "pattern_text": corr.pattern_text,
                    "before_json": corr.before_json,
                    "after_json": corr.after_json,
                    "notes": corr.notes,
                    "hits": corr.hits,
                }
            )
        return output


def list_corrections() -> List[Dict[str, Any]]:
    with SessionLocal() as session:
        corrections = session.execute(
            select(Correction).order_by(Correction.hits.desc(), Correction.created_at.desc())
        ).scalars().all()
        return [
            {
                "id": corr.id,
                "pattern_hash": corr.pattern_hash,
                "pattern_text": corr.pattern_text,
                "notes": corr.notes,
                "hits": corr.hits,
            }
            for corr in corrections
        ]


def delete_correction(correction_id: int) -> bool:
    with get_session() as session:
        correction = session.get(Correction, correction_id)
        if not correction:
            return False
        session.delete(correction)
        return True


def bump_correction_hit(correction_id: int) -> None:
    with get_session() as session:
        correction = session.get(Correction, correction_id)
        if not correction:
            return
        correction.hits += 1
        correction.last_used_at = datetime.now(timezone.utc)


def record_workspace_action(
    *,
    actor: Optional[str],
    action_type: str,
    status: str,
    order_id: Optional[int] = None,
    order_number: Optional[str] = None,
    processing_batch_id: Optional[int] = None,
    requested_message: Optional[str] = None,
    tool_name: Optional[str] = None,
    input_json: Optional[Any] = None,
    output_json: Optional[Any] = None,
    requires_confirmation: bool = False,
    confirmed: bool = False,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    def _dump(value: Optional[Any]) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, default=str)

    with get_session() as session:
        action = WorkspaceAction(
            actor=(actor or "").strip() or None,
            action_type=(action_type or "workspace_action").strip(),
            order_id=order_id,
            order_number=(order_number or "").strip() or None,
            processing_batch_id=processing_batch_id,
            status=(status or "").strip(),
            requested_message=requested_message,
            tool_name=tool_name,
            input_json=_dump(input_json),
            output_json=_dump(output_json),
            requires_confirmation=bool(requires_confirmation),
            confirmed=bool(confirmed),
            error_message=error_message,
        )
        session.add(action)
        session.flush()
        return {
            "id": action.id,
            "created_at": utc_isoformat(action.created_at),
            "status": action.status,
        }


__all__ = [
    "init_db",
    "BetaSession",
    "BetaJournalEntry",
    "BetaHardRule",
    "BetaLearnedNote",
    "backfill_telegram_file_hashes",
    "insert_extraction_with_rows",
    "create_or_get_telegram_intake",
    "create_telegram_file_record",
    "update_telegram_file_record",
    "touch_telegram_file_record",
    "soft_delete_telegram_file_record",
    "mark_telegram_file_labels_printed",
    "mark_telegram_file_linked_order_opened",
    "mark_telegram_file_pdf_printed",
    "list_telegram_files",
    "count_untouched_telegram_files",
    "get_telegram_file_counts",
    "find_telegram_file_record",
    "find_telegram_file_by_sha256",
    "find_possible_duplicate_order",
    "list_unfinished_telegram_file_ids",
    "get_telegram_file",
    "create_whatsapp_file_record",
    "update_whatsapp_file_record",
    "list_whatsapp_files",
    "get_whatsapp_file",
    "mark_whatsapp_file_deleted",
    "update_order_rows",
    "reopen_order_for_correction",
    "list_order_revisions",
    "get_orders",
    "get_orders_by_identifiers",
    "get_order_with_extraction",
    "delete_order",
    "get_all_rows_for_export",
    "save_correction",
    "find_similar_corrections",
    "list_corrections",
    "delete_correction",
    "bump_correction_hit",
    "record_workspace_action",
    "MANUAL_ORDER_STATUSES",
    "create_manual_order",
    "list_manual_orders",
    "get_manual_order",
    "update_manual_order",
    "duplicate_manual_order",
    "delete_manual_order",
    "manual_order_number_exists",
    "send_manual_order_to_processing",
    "backfill_manual_glass_types",
    "list_manual_glass_types",
    "backfill_manual_clients",
    "list_manual_clients",
    "next_manual_order_number",
    "get_manual_print_settings",
    "save_manual_print_settings",
]


# Integration records share the existing database; orders stay in their original tables.
class WorkflowJob(Base):
    __tablename__ = "workflow_jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    order_ref: Mapped[str] = mapped_column(String(80), index=True)
    order_version: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer, default=1)
    rounded: Mapped[bool] = mapped_column(Boolean, default=False)
    grouped: Mapped[bool] = mapped_column(Boolean, default=False)
    snapshot_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class WorkflowArtifact(Base):
    __tablename__ = "workflow_artifacts"
    id: Mapped[str] = mapped_column(String(48), primary_key=True)
    order_ref: Mapped[str] = mapped_column(String(80), index=True)
    job_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    job_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    kind: Mapped[str] = mapped_column(String(40))
    media_type: Mapped[str] = mapped_column(String(80))
    sha256: Mapped[str] = mapped_column(String(64))
    content: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class McpOperation(Base):
    __tablename__ = "mcp_operations"
    __table_args__ = (UniqueConstraint("actor", "tool", "idempotency_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    actor: Mapped[str] = mapped_column(String(80))
    tool: Mapped[str] = mapped_column(String(80))
    idempotency_key: Mapped[str] = mapped_column(String(128))
    request_hash: Mapped[str] = mapped_column(String(64))
    result_json: Mapped[str] = mapped_column(Text)


class McpAudit(Base):
    __tablename__ = "mcp_audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    actor: Mapped[str] = mapped_column(String(80))
    source: Mapped[str] = mapped_column(String(20), default="mcp")
    tool: Mapped[str] = mapped_column(String(80))
    order_ref: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    request_id: Mapped[str] = mapped_column(String(36), index=True)
    outcome: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AppDocument(Base):
    __tablename__ = "app_documents"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    content_json: Mapped[str] = mapped_column(Text)


class ManualOrderId(Base):
    __tablename__ = "manual_order_ids"
    __table_args__ = {"sqlite_autoincrement": True}
    id: Mapped[int] = mapped_column(Integer, primary_key=True)


class ExtractedOrderId(Base):
    __tablename__ = "extracted_order_ids"
    __table_args__ = {"sqlite_autoincrement": True}
    id: Mapped[int] = mapped_column(Integer, primary_key=True)


def _reserve_order_id(session, model):
    reservation = model()
    session.add(reservation)
    session.flush()
    return reservation.id


class FleteDaljeDocument(Base):
    """Standalone delivery archive. Deliberately has no foreign keys to orders."""
    __tablename__ = 'flete_dalje_documents'
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    __table_args__ = (UniqueConstraint('client_key', 'number', name='uq_fd_client_number'),)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    client_key: Mapped[str] = mapped_column(String(1000), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    content_json: Mapped[str] = mapped_column(Text, nullable=False)


class FleteDaljePayment(Base):
    """Client payments belong exclusively to the standalone delivery module."""
    __tablename__ = 'flete_dalje_payments'
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    voided: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    content_json: Mapped[str] = mapped_column(Text, nullable=False)


class FleteDaljeOpeningBalance(Base):
    """One starting balance per normalized client, separate from documents/payments."""
    __tablename__ = 'flete_dalje_opening_balances'
    client_key: Mapped[str] = mapped_column(String(1000), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    content_json: Mapped[str] = mapped_column(Text, nullable=False)
