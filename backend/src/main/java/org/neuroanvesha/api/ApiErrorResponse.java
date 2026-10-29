package org.neuroanvesha.api;

import java.time.Instant;

public record ApiErrorResponse(ErrorBody error) {
    public record ErrorBody(String code, String message, String requestId, Instant timestamp) {}
}
