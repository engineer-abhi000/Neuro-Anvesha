package org.neuroanvesha.model;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Pattern;
import java.time.Instant;
import java.util.*;
import org.neuroanvesha.api.ApiException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.*;

record ModelCreateRequest(@NotBlank String name, @NotBlank String version, @NotBlank String architecture,
                          @NotBlank String checkpointReference, @NotBlank String preprocessingVersion,
                          @NotEmpty Map<@NotBlank String, @NotBlank String> classMapping) {}
record ModelResponse(UUID id, String name, String version, String architecture, String checkpointReference,
                     String preprocessingVersion, Map<String,String> classMapping, String status, Instant createdAt) {}
record ModelListResponse(List<ModelResponse> items, String nextCursor) {}
record PerformanceMetric(String name, Double value, String unit) {}
record PerformanceResponse(UUID modelVersionId, String datasetName, String split, Instant evaluatedAt, List<PerformanceMetric> metrics) {}

@RestController
@RequestMapping("/models")
class ModelController {
    private final ModelService service;
    ModelController(ModelService service) { this.service = service; }
    @PostMapping ModelResponse create(@Valid @RequestBody ModelCreateRequest request) { return service.create(request); }
    @GetMapping ModelListResponse list() { return new ModelListResponse(service.list(), null); }
    @GetMapping("/{id}/performance") PerformanceResponse performance(@PathVariable UUID id) { return service.performance(id); }
}
@org.springframework.stereotype.Service
class ModelService {
    private final JdbcTemplate jdbc; private final ObjectMapper mapper;
    ModelService(JdbcTemplate jdbc, ObjectMapper mapper) { this.jdbc = jdbc; this.mapper = mapper; }
    ModelResponse create(ModelCreateRequest r) {
        UUID id = UUID.randomUUID();
        try {
            return jdbc.queryForObject("INSERT INTO model_versions(id,name,version,architecture,checkpoint_reference,preprocessing_version,class_mapping) VALUES (?,?,?,?,?,?,?::jsonb) RETURNING id,name,version,architecture,checkpoint_reference,preprocessing_version,class_mapping,status,created_at", (rs,n) -> map(rs), id, r.name().trim(), r.version().trim(), r.architecture().trim(), r.checkpointReference().trim(), r.preprocessingVersion().trim(), mapper.writeValueAsString(r.classMapping()));
        } catch (JsonProcessingException ex) { throw new IllegalArgumentException("Could not serialize class mapping", ex); }
    }
    List<ModelResponse> list() { return jdbc.query("SELECT id,name,version,architecture,checkpoint_reference,preprocessing_version,class_mapping,status,created_at FROM model_versions ORDER BY created_at DESC", (rs,n) -> map(rs)); }
    PerformanceResponse performance(UUID id) {
        ModelResponse model = jdbc.query("SELECT id,name,version,architecture,checkpoint_reference,preprocessing_version,class_mapping,status,created_at FROM model_versions WHERE id=?", (rs,n) -> map(rs), id).stream().findFirst().orElseThrow(() -> ApiException.notFound("Model version was not found."));
        List<Map<String,Object>> rows = jdbc.queryForList("SELECT e.dataset_reference,e.training_configuration->>'split' AS split,e.completed_at,m.metric_name,m.metric_value,m.metric_unit FROM experiments e JOIN experiment_metrics m ON m.experiment_id=e.id WHERE e.model_version_id=? AND e.status='completed' AND e.result_type='verified' ORDER BY e.completed_at DESC", id);
        if (rows.isEmpty()) return new PerformanceResponse(model.id(), null, null, null, List.of());
        Map<String,Object> first = rows.get(0); List<PerformanceMetric> metrics = rows.stream().map(row -> new PerformanceMetric((String) row.get("metric_name"), ((Number)row.get("metric_value")).doubleValue(), (String)row.get("metric_unit"))).toList();
        Instant evaluated = first.get("completed_at") instanceof java.sql.Timestamp t ? t.toInstant() : null;
        return new PerformanceResponse(model.id(), (String)first.get("dataset_reference"), (String)first.get("split"), evaluated, metrics);
    }
    private ModelResponse map(java.sql.ResultSet rs) throws java.sql.SQLException {
        Map<String,String> mapping;
        try { mapping = mapper.readValue(rs.getString("class_mapping"), mapper.getTypeFactory().constructMapType(Map.class, String.class, String.class)); }
        catch (Exception ex) { mapping = Map.of(); }
        return new ModelResponse(rs.getObject("id", UUID.class), rs.getString("name"), rs.getString("version"), rs.getString("architecture"), rs.getString("checkpoint_reference"), rs.getString("preprocessing_version"), mapping, rs.getString("status"), rs.getTimestamp("created_at").toInstant());
    }
}
