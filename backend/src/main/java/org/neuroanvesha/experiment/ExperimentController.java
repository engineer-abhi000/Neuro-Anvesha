package org.neuroanvesha.experiment;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.validation.Valid;
import jakarta.validation.constraints.*;
import java.math.BigDecimal;
import java.time.Instant;
import java.util.*;
import org.neuroanvesha.api.ApiException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;

record MetricInput(@NotBlank String name, @NotNull BigDecimal value, String unit) {}
record ExperimentCreateRequest(@NotBlank String name, @NotBlank String status, UUID modelVersionId,
        @NotBlank String datasetReference, @NotBlank @Pattern(regexp="demo|verified") String resultType,
        Map<String,Object> configuration, Map<String,Object> hardware, Map<String,Object> benchmark,
        List<@Valid MetricInput> metrics) {}
record MetricResponse(String name, Double value, String unit) {}
record ExperimentResponse(UUID id, String name, String status, UUID modelVersionId, String datasetReference,
        Map<String,Object> configuration, Map<String,Object> hardware, Map<String,Object> benchmark,
        List<MetricResponse> metrics, String resultType, Instant createdAt, Instant completedAt) {}
record ExperimentListResponse(List<ExperimentResponse> items, String nextCursor) {}

@RestController
@RequestMapping("/experiments")
class ExperimentController {
    private final ExperimentService service;
    ExperimentController(ExperimentService service) { this.service = service; }
    @PostMapping ExperimentResponse create(@Valid @RequestBody ExperimentCreateRequest request) { return service.create(request); }
    @GetMapping ExperimentListResponse list(@RequestParam(defaultValue="100") int limit, @RequestParam(required=false) String cursor) {
        if (limit < 1 || limit > 500) throw ApiException.badRequest("limit must be between 1 and 500.");
        return new ExperimentListResponse(service.list(limit), null);
    }
    @GetMapping("/{id}") ExperimentResponse get(@PathVariable UUID id) { return service.get(id); }
}
@org.springframework.stereotype.Service
class ExperimentService {
    private final JdbcTemplate jdbc; private final ObjectMapper mapper;
    ExperimentService(JdbcTemplate jdbc, ObjectMapper mapper) { this.jdbc = jdbc; this.mapper = mapper; }
    @Transactional ExperimentResponse create(ExperimentCreateRequest r) {
        if (!Set.of("running","completed","failed").contains(r.status())) throw ApiException.badRequest("status must be running, completed, or failed.");
        if ("verified".equals(r.resultType())) throw ApiException.forbidden("Verified experiment records can only be written by a trusted evaluation pipeline.");
        if ("completed".equals(r.status()) && (r.metrics() == null || r.metrics().isEmpty())) throw ApiException.badRequest("Completed experiments require at least one metric.");
        UUID id = UUID.randomUUID();
        try {
            jdbc.update("INSERT INTO experiments(id,name,status,model_version_id,dataset_reference,result_type,training_configuration,hardware_details,benchmark_details,completed_at) VALUES (?,?,?,?,?,?::varchar,?::jsonb,?::jsonb,?::jsonb,CASE WHEN ?='completed' THEN now() ELSE NULL END)", id, r.name().trim(), r.status(), r.modelVersionId(), r.datasetReference().trim(), r.resultType(), json(r.configuration()), json(r.hardware()), json(r.benchmark()), r.status());
            for (MetricInput metric : Optional.ofNullable(r.metrics()).orElse(List.of())) jdbc.update("INSERT INTO experiment_metrics(id,experiment_id,metric_name,metric_value,metric_unit) VALUES (?,?,?,?,?)", UUID.randomUUID(), id, metric.name().trim(), metric.value(), metric.unit() == null ? "" : metric.unit());
        } catch (JsonProcessingException ex) { throw new IllegalArgumentException("Could not serialize experiment data", ex); }
        return get(id);
    }
    List<ExperimentResponse> list(int limit) { return jdbc.query("SELECT id,name,status,model_version_id,dataset_reference,training_configuration,hardware_details,benchmark_details,result_type,created_at,completed_at FROM experiments ORDER BY created_at DESC LIMIT ?", (rs,n) -> toResponse(rs), limit); }
    ExperimentResponse get(UUID id) { return jdbc.query("SELECT id,name,status,model_version_id,dataset_reference,training_configuration,hardware_details,benchmark_details,result_type,created_at,completed_at FROM experiments WHERE id=?", (rs,n) -> toResponse(rs), id).stream().findFirst().orElseThrow(() -> ApiException.notFound("Experiment was not found.")); }
    private String json(Map<String,Object> value) throws JsonProcessingException { return mapper.writeValueAsString(value == null ? Map.of() : value); }
    private ExperimentResponse toResponse(java.sql.ResultSet rs) throws java.sql.SQLException {
        UUID id=rs.getObject("id",UUID.class); List<MetricResponse> metrics=jdbc.query("SELECT metric_name,metric_value,metric_unit FROM experiment_metrics WHERE experiment_id=? ORDER BY metric_name", (mr,n)->new MetricResponse(mr.getString(1),mr.getBigDecimal(2).doubleValue(),mr.getString(3)),id);
        return new ExperimentResponse(id,rs.getString("name"),rs.getString("status"),(UUID)rs.getObject("model_version_id"),rs.getString("dataset_reference"),readMap(rs.getString("training_configuration")),readMap(rs.getString("hardware_details")),readMap(rs.getString("benchmark_details")),metrics,rs.getString("result_type"),rs.getTimestamp("created_at").toInstant(),rs.getTimestamp("completed_at") == null ? null : rs.getTimestamp("completed_at").toInstant());
    }
    private Map<String,Object> readMap(String json) { try { return mapper.readValue(json,new TypeReference<>(){}); } catch(Exception ex) { return Map.of(); } }
}
