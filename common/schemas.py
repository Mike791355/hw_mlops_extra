"""
Pydantic схемы данных для платформы OlistGuard (Fraud Detection).
Единый контракт обмена данными между REST API, Kafka и Feature Store.
"""

from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field


class OrderTransactionInput(BaseModel):
    """Схема входной транзакции заказа для оценки риска фрода."""
    order_id: str = Field(..., description="Уникальный идентификатор заказа")
    customer_id: str = Field(..., description="ID покупателя для заказа")
    customer_unique_id: Optional[str] = Field(None, description="Глобальный ID пользователя")
    customer_state: str = Field(..., min_length=2, max_length=2, description="Штат покупателя (напр. SP, RJ)")
    seller_state_first: str = Field(..., min_length=2, max_length=2, description="Штат основного продавца")
    is_interstate_order: int = Field(..., ge=0, le=1, description="1, если штаты продавца и покупателя различаются")
    total_items_count: int = Field(..., ge=1, description="Количество позиций в заказе")
    total_products_price: float = Field(..., ge=0.0, description="Суммарная стоимость товаров (BRL)")
    total_freight_value: float = Field(..., ge=0.0, description="Суммарная стоимость доставки (BRL)")
    freight_ratio: float = Field(..., ge=0.0, description="Отношение доставки к цене товаров")
    total_payment_value: float = Field(..., ge=0.0, description="Суммарный платеж покупателя")
    max_installments: int = Field(..., ge=1, le=36, description="Максимальное число рассрочек")
    payment_sequential_count: int = Field(default=1, ge=1, description="Количество платежей/попыток")
    has_credit_card: int = Field(..., ge=0, le=1, description="Использовалась ли кредитная карта")
    has_voucher: int = Field(..., ge=0, le=1, description="Использовался ли ваучер/промокод")
    has_boleto: int = Field(..., ge=0, le=1, description="Использовался ли банковский платеж Boleto")
    max_product_weight_g: float = Field(..., ge=0.0, description="Максимальный вес товара в граммах")
    order_hour: int = Field(..., ge=0, le=23, description="Час оформления заказа (0..23)")
    order_dayofweek: int = Field(..., ge=0, le=6, description="День недели (0 - Пн, 6 - Вс)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "order_id": "ord_88291a9b",
                "customer_id": "cust_1982a",
                "customer_unique_id": "user_49182",
                "customer_state": "RJ",
                "seller_state_first": "SP",
                "is_interstate_order": 1,
                "total_items_count": 2,
                "total_products_price": 450.0,
                "total_freight_value": 45.0,
                "freight_ratio": 0.10,
                "total_payment_value": 495.0,
                "max_installments": 10,
                "payment_sequential_count": 1,
                "has_credit_card": 1,
                "has_voucher": 0,
                "has_boleto": 0,
                "max_product_weight_g": 1200.0,
                "order_hour": 14,
                "order_dayofweek": 2,
            }
        }
    }


class FraudPredictionResponse(BaseModel):
    """Схема ответа сервиса скоринга антифрода."""
    order_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0, description="Оценка вероятности мошенничества")
    is_fraud: bool = Field(..., description="Решение: мошенническая транзакция или нет")
    action: Literal["APPROVE", "MANUAL_REVIEW", "REJECT"] = Field(
        ..., description="Рекомендуемое бизнес-действие"
    )
    model_version: str = Field(..., description="Версия модели скоринга")
    scored_at: datetime = Field(default_factory=datetime.utcnow, description="Время скоринга (UTC)")


class FraudAlertEvent(BaseModel):
    """Событие подозрительной транзакции для публикации в топик Kafka alerts."""
    order_id: str
    customer_id: str
    fraud_probability: float
    action: str
    risk_factors: list[str] = Field(default_factory=list, description="Сработавшие факторы риска")
    alert_timestamp: datetime = Field(default_factory=datetime.utcnow)
