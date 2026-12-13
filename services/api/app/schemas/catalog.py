from datetime import datetime
from typing import Any, List, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field


class CategoryNode(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    name: str
    description: Optional[str] = None
    parent_id: Optional[UUID] = None
    children: List["CategoryNode"] = Field(default_factory=list)


class VariantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    sku: str
    title: str
    price_cents: int
    is_final_sale: bool
    on_hand: int = 0
    reserved: int = 0
    available_qty: int = 0


class ProductListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    title: str
    primary_image_url: Optional[str] = None
    min_price_cents: int
    category_id: Optional[UUID] = None
    category_name: Optional[str] = None
    total_variants: int


class ProductDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    title: str
    description: str
    primary_image_url: Optional[str] = None
    is_active: bool
    category_id: Optional[UUID] = None
    category_name: Optional[str] = None
    variants: List[VariantOut] = Field(default_factory=list)
    created_at: datetime


class ProductFilterParams(BaseModel):
    q: Optional[str] = None
    category_slug: Optional[str] = None
    min_price_cents: Optional[int] = None
    max_price_cents: Optional[int] = None
    in_stock_only: bool = False
    sort_by: str = Field(default="relevance", pattern="^(relevance|price_asc|price_desc|newest)$")
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=24, ge=1, le=100)


class PaginatedProducts(BaseModel):
    items: List[ProductListItem]
    total: int
    page: int
    limit: int
    total_pages: int


class ProductCreate(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    slug: str = Field(..., min_length=2, max_length=150, pattern="^[a-z0-9]+(?:-[a-z0-9]+)*$")
    description: str = ""
    category_id: Optional[UUID] = None
    primary_image_url: Optional[str] = None
    variants: List["VariantCreate"] = Field(..., min_length=1)


class VariantCreate(BaseModel):
    sku: str = Field(..., min_length=2, max_length=64)
    title: str = Field(default="Default", max_length=120)
    price_cents: int = Field(..., ge=0)
    is_final_sale: bool = False
    initial_stock: int = Field(default=0, ge=0)


class CategoryCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    slug: str = Field(..., min_length=2, max_length=120, pattern="^[a-z0-9]+(?:-[a-z0-9]+)*$")
    description: Optional[str] = None
    parent_id: Optional[UUID] = None
