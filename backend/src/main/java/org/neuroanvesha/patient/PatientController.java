package org.neuroanvesha.patient;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import java.time.Instant;
import java.util.UUID;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.*;
import org.neuroanvesha.api.ApiException;

record PatientRequest(@NotBlank @Pattern(regexp = "[A-Za-z0-9][A-Za-z0-9._-]{2,63}", message = "patientIdentifier must be 3–64 letters, digits, dots, underscores, or hyphens") String patientIdentifier) {}
record PatientResponse(UUID id, String patientIdentifier, Instant createdAt) {}
record PatientListResponse(java.util.List<PatientResponse> items, String nextCursor) {}

@RestController
@RequestMapping("/patients")
class PatientController {
    private final PatientService service;
    PatientController(PatientService service) { this.service = service; }
    @PostMapping PatientResponse create(@Valid @RequestBody PatientRequest request) { return service.create(request); }
    @GetMapping PatientListResponse list(@RequestParam(required = false) String search, @RequestParam(defaultValue = "100") int limit) {
        if (limit < 1 || limit > 500) throw ApiException.badRequest("limit must be between 1 and 500.");
        return new PatientListResponse(service.list(search, limit), null);
    }
    @GetMapping("/{id}") PatientResponse get(@PathVariable UUID id) { return service.get(id); }
}
@org.springframework.stereotype.Service
class PatientService {
    private final JdbcTemplate jdbc;
    PatientService(JdbcTemplate jdbc) { this.jdbc = jdbc; }
    PatientResponse create(PatientRequest request) {
        UUID id = UUID.randomUUID();
        return jdbc.queryForObject("INSERT INTO patients(id,patient_identifier) VALUES (?,?) RETURNING id,patient_identifier,created_at", (rs,n) -> new PatientResponse(rs.getObject(1, UUID.class), rs.getString(2), rs.getTimestamp(3).toInstant()), id, request.patientIdentifier().trim());
    }
    java.util.List<PatientResponse> list(String search, int limit) {
        String term = search == null ? "" : search.trim().toLowerCase();
        return jdbc.query("SELECT id,patient_identifier,created_at FROM patients WHERE lower(patient_identifier) LIKE ? ORDER BY created_at DESC LIMIT ?", (rs,n) -> new PatientResponse(rs.getObject(1, UUID.class), rs.getString(2), rs.getTimestamp(3).toInstant()), "%" + term + "%", limit);
    }
    PatientResponse get(UUID id) {
        return jdbc.query("SELECT id,patient_identifier,created_at FROM patients WHERE id=?", (rs,n) -> new PatientResponse(rs.getObject(1, UUID.class), rs.getString(2), rs.getTimestamp(3).toInstant()), id).stream().findFirst().orElseThrow(() -> ApiException.notFound("Patient record was not found."));
    }
}
