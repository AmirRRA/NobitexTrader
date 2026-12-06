from enum import StrEnum


class Reason(StrEnum):
    SL = "Stoploss"
    TP = "Takeprofit"
    TS = "TimeStop"


class Result(StrEnum):
    WIN = "Win"
    LOSS = "Loss"