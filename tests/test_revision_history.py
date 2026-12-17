from decimal import Decimal
from app.analytics.routes import revision_outcome

def test_revision_outcome_negative():
    result, status = revision_outcome(Decimal('300'), Decimal('0'))
    assert result == Decimal('-300') and status == 'negative'

def test_revision_outcome_positive():
    result, status = revision_outcome(Decimal('100'), Decimal('500'))
    assert result == Decimal('400') and status == 'positive'

def test_revision_outcome_zero():
    result, status = revision_outcome(Decimal('250'), Decimal('250'))
    assert result == Decimal('0') and status == 'zero'
