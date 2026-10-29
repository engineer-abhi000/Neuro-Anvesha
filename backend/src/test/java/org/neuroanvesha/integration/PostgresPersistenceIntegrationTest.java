package org.neuroanvesha.integration;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.UUID;
import org.flywaydb.core.Flyway;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.boot.test.context.SpringBootTest.WebEnvironment.RANDOM_PORT;

/** Runs only against an explicitly configured, disposable PostgreSQL database. */
@SpringBootTest(webEnvironment = RANDOM_PORT)
@EnabledIfEnvironmentVariable(named = "TEST_DATABASE_URL", matches = "jdbc:postgresql:.*")
class PostgresPersistenceIntegrationTest {
    private static final String API_PREFIX = "/api/v1";
    private static final String STORAGE_ROOT = Path.of("target", "postgres-integration-mri").toAbsolutePath().toString();
    private static final byte[] PNG_SIGNATURE = new byte[] {(byte) 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};

    @DynamicPropertySource
    static void databaseProperties(DynamicPropertyRegistry properties) {
        properties.add("spring.datasource.url", () -> System.getenv("TEST_DATABASE_URL"));
        properties.add("spring.datasource.username", () -> System.getenv("TEST_DATABASE_USERNAME"));
        properties.add("spring.datasource.password", () -> System.getenv("TEST_DATABASE_PASSWORD"));
        properties.add("neuroanvesha.storage.root", () -> STORAGE_ROOT);
        // Keep the oversize request small while exercising the configured servlet limit handler.
        properties.add("spring.servlet.multipart.max-file-size", () -> "1MB");
        properties.add("spring.servlet.multipart.max-request-size", () -> "2MB");
    }

    @Autowired TestRestTemplate http;
    @Autowired JdbcTemplate jdbc;
    @Autowired ObjectMapper mapper;
    @Autowired Flyway flyway;

    @Test
    void verifiesMigrationPersistenceConstraintsUploadsAnalysisAndDashboard() throws Exception {
        try (var connection = jdbc.getDataSource().getConnection()) {
            assertTrue(connection.getMetaData().getURL().startsWith("jdbc:postgresql:"));
        }
        assertEquals("1", flyway.info().current().getVersion().getVersion());
        assertEquals(1, flyway.info().applied().length, "a clean database should contain only the initial migration");
        assertSchema();

        long patientsBefore = count("patients");
        long scansBefore = count("mri_scans");
        long experimentsBefore = count("experiments");
        long tumorsBefore = jdbc.queryForObject("SELECT count(DISTINCT j.scan_id) FROM predictions p JOIN analysis_jobs j ON j.id=p.analysis_job_id WHERE lower(p.predicted_class) <> 'no tumor'", Long.class);
        long followUpsBefore = jdbc.queryForObject("SELECT count(*) FROM (SELECT patient_id FROM mri_scans WHERE patient_id IS NOT NULL GROUP BY patient_id HAVING count(*) > 1) f", Long.class);

        String identifier = "IT-" + UUID.randomUUID();
        JsonNode patient = postJson("/api/v1/patients", "{\"patientIdentifier\":\"" + identifier + "\"}", HttpStatus.OK);
        UUID patientId = UUID.fromString(patient.path("id").asText());
        assertEquals(identifier, getJson("/api/v1/patients/" + patientId).path("patientIdentifier").asText());
        assertEquals(1, getJson("/api/v1/patients?search=" + identifier).path("items").size());
        assertPostError("/api/v1/patients", "{\"patientIdentifier\":\"" + identifier + "\"}", HttpStatus.CONFLICT, "DUPLICATE_RESOURCE");
        assertPostError("/api/v1/patients", "{\"patientIdentifier\":\"x\"}", HttpStatus.BAD_REQUEST, "VALIDATION_ERROR");
        assertGetError("/api/v1/patients/" + UUID.randomUUID(), HttpStatus.NOT_FOUND, "NOT_FOUND");

        byte[] png = new byte[32];
        System.arraycopy(PNG_SIGNATURE, 0, png, 0, PNG_SIGNATURE.length);
        assertUploadError(new byte[] {1, 2, 3, 4, 5, 6, 7, 8}, "bad.png", patientId, HttpStatus.BAD_REQUEST, "INVALID_REQUEST");
        assertUploadError(png, "orphan.png", UUID.randomUUID(), HttpStatus.NOT_FOUND, "NOT_FOUND");
        JsonNode scan = upload(png, "synthetic.png", patientId);
        UUID scanId = UUID.fromString(scan.path("id").asText());
        assertEquals(scanId, UUID.fromString(getJson("/api/v1/scans/" + scanId).path("id").asText()));
        String storageKey = jdbc.queryForObject("SELECT storage_key FROM mri_scans WHERE id=?", String.class, scanId);
        assertArrayEquals(png, Files.readAllBytes(Path.of(STORAGE_ROOT, storageKey)));
        assertEquals("image/png", jdbc.queryForObject("SELECT mime_type FROM mri_scans WHERE id=?", String.class, scanId));
        byte[] tooLarge = new byte[1024 * 1024 + 1];
        System.arraycopy(PNG_SIGNATURE, 0, tooLarge, 0, PNG_SIGNATURE.length);
        assertUploadError(tooLarge, "large.png", patientId, HttpStatus.PAYLOAD_TOO_LARGE, "FILE_TOO_LARGE");

        UUID modelId = createModel();
        String experimentName = "integration-" + UUID.randomUUID();
        JsonNode experiment = postJson("/api/v1/experiments",
                "{\"name\":\"" + experimentName + "\",\"status\":\"completed\",\"modelVersionId\":\"" + modelId + "\",\"datasetReference\":\"synthetic-fixture\",\"resultType\":\"demo\",\"configuration\":{\"seed\":17},\"hardware\":{\"accelerator\":\"test\"},\"benchmark\":{\"split\":\"test\"},\"metrics\":[{\"name\":\"accuracy\",\"value\":0.75,\"unit\":\"fraction\"}]}", HttpStatus.OK);
        UUID experimentId = UUID.fromString(experiment.path("id").asText());
        JsonNode retrievedExperiment = getJson("/api/v1/experiments/" + experimentId);
        assertEquals(1, retrievedExperiment.path("metrics").size());
        assertEquals(17, retrievedExperiment.path("configuration").path("seed").asInt());
        assertTrue(getJson("/api/v1/experiments").path("items").toString().contains(experimentId.toString()));
        assertEquals(experimentsBefore + 1, count("experiments"));
        assertPostError("/api/v1/experiments",
                "{\"name\":\"public-verified\",\"status\":\"completed\",\"modelVersionId\":\"" + modelId + "\",\"datasetReference\":\"synthetic\",\"resultType\":\"verified\",\"metrics\":[{\"name\":\"accuracy\",\"value\":1,\"unit\":\"fraction\"}]}", HttpStatus.FORBIDDEN, "FORBIDDEN");

        // Check PostgreSQL constraints directly, independently of API-level reference checks.
        assertThrows(org.springframework.dao.DataIntegrityViolationException.class, () -> jdbc.update(
                "INSERT INTO mri_scans(id,patient_id,original_filename,modality,mime_type,storage_key) VALUES (?,?,?,'MRI','image/png',?)",
                UUID.randomUUID(), UUID.randomUUID(), "fk-test.png", "fk-test-" + UUID.randomUUID()));
        assertThrows(org.springframework.dao.DataIntegrityViolationException.class, () -> jdbc.update(
                "INSERT INTO analysis_jobs(id,scan_id,model_version_id,status) VALUES (?,?,?,'invented')",
                UUID.randomUUID(), scanId, modelId));

        JsonNode submitted = postJson("/api/v1/analyses", "{\"studyId\":\"" + scanId + "\",\"modelVersionId\":\"" + modelId + "\"}", HttpStatus.ACCEPTED);
        UUID runId = UUID.fromString(submitted.path("runId").asText());
        JsonNode analysis = awaitAnalysis(runId);
        assertEquals("failed", analysis.path("status").asText());
        assertEquals("ANALYSIS_PROVIDER_UNAVAILABLE", analysis.path("error").path("code").asText());
        assertTrue(analysis.path("result").isMissingNode() || analysis.path("result").isNull());
        assertEquals(0, jdbc.queryForObject("SELECT count(*) FROM predictions WHERE analysis_job_id=?", Integer.class, runId));
        assertEquals("failed", jdbc.queryForObject("SELECT status FROM analysis_jobs WHERE id=?", String.class, runId));
        assertNotNull(jdbc.queryForObject("SELECT started_at FROM analysis_jobs WHERE id=?", java.sql.Timestamp.class, runId));

        upload(png, "follow-up.png", patientId);
        JsonNode dashboard = getJson("/api/v1/dashboard/summary");
        assertEquals(patientsBefore + 1, dashboard.path("statistics").path("totalPatients").asLong());
        assertEquals(scansBefore + 2, dashboard.path("statistics").path("mriScans").asLong());
        assertEquals(followUpsBefore + 1, dashboard.path("statistics").path("followUpCases").asLong());
        assertEquals(tumorsBefore, dashboard.path("statistics").path("tumorCases").asLong());
        assertTrue(containsRun(dashboard.path("recentAnalyses"), runId));
    }

    private void assertSchema() {
        String[] tables = {"patients", "model_versions", "mri_scans", "analysis_jobs", "predictions", "experiments", "experiment_metrics"};
        for (String table : tables) {
            assertEquals(1, jdbc.queryForObject("SELECT count(*) FROM information_schema.tables WHERE table_schema=current_schema() AND table_name=?", Integer.class, table), table);
        }
        assertTrue(constraintExists("patients", "patient_identifier"));
        assertTrue(constraintExists("model_versions", "name"));
        assertTrue(constraintExists("mri_scans", "patient_id"));
        assertTrue(constraintExists("analysis_jobs", "scan_id"));
        assertTrue(constraintExists("analysis_jobs", "status"));
        assertTrue(constraintExists("experiments", "status"));
        assertTrue(constraintExists("experiment_metrics", "experiment_id"));
        assertTrue(constraintExists("experiment_metrics", "uq_experiment_metric"));
    }

    private boolean constraintExists(String table, String fragment) {
        return jdbc.queryForObject("SELECT count(*) FROM pg_constraint c JOIN pg_class t ON t.oid=c.conrelid WHERE t.relname=? AND c.conname ILIKE ?", Integer.class, table, "%" + fragment + "%") > 0;
    }

    private UUID createModel() throws Exception {
        JsonNode model = postJson("/api/v1/models", "{\"name\":\"integration-model-" + UUID.randomUUID() + "\",\"version\":\"1\",\"architecture\":\"fixture\",\"checkpointReference\":\"not-loaded\",\"preprocessingVersion\":\"fixture-v1\",\"classMapping\":{\"No Tumor\":\"0\",\"Tumor\":\"1\"}}", HttpStatus.OK);
        UUID modelId = UUID.fromString(model.path("id").asText());
        assertTrue(getJson("/api/v1/models").path("items").toString().contains(modelId.toString()));
        return modelId;
    }

    private JsonNode upload(byte[] bytes, String filename, UUID patientId) throws Exception {
        ResponseEntity<String> response = uploadResponse(bytes, filename, patientId);
        assertEquals(HttpStatus.OK, response.getStatusCode(), response.getBody());
        return mapper.readTree(response.getBody());
    }

    private void assertUploadError(byte[] bytes, String filename, UUID patientId, HttpStatus status, String code) throws Exception {
        ResponseEntity<String> response = uploadResponse(bytes, filename, patientId);
        assertEquals(status, response.getStatusCode(), response.getBody());
        assertEquals(code, mapper.readTree(response.getBody()).path("error").path("code").asText());
    }

    private ResponseEntity<String> uploadResponse(byte[] bytes, String filename, UUID patientId) {
        MultiValueMap<String, Object> parts = new LinkedMultiValueMap<>();
        parts.add("file", new ByteArrayResource(bytes) { @Override public String getFilename() { return filename; } });
        parts.add("patientId", patientId.toString());
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        return http.postForEntity(contextRelativePath("/api/v1/scans"), new HttpEntity<>(parts, headers), String.class);
    }

    private JsonNode postJson(String path, String body, HttpStatus expected) throws Exception {
        ResponseEntity<String> response = postResponse(path, body);
        assertEquals(expected, response.getStatusCode(), response.getBody());
        return mapper.readTree(response.getBody());
    }

    private void assertPostError(String path, String body, HttpStatus status, String code) throws Exception {
        ResponseEntity<String> response = postResponse(path, body);
        assertEquals(status, response.getStatusCode(), response.getBody());
        assertEquals(code, mapper.readTree(response.getBody()).path("error").path("code").asText());
    }

    private ResponseEntity<String> postResponse(String path, String body) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        return http.postForEntity(contextRelativePath(path), new HttpEntity<>(body, headers), String.class);
    }

    private JsonNode getJson(String path) throws Exception {
        return mapper.readTree(http.getForObject(contextRelativePath(path), String.class));
    }

    private void assertGetError(String path, HttpStatus status, String code) throws Exception {
        ResponseEntity<String> response = http.getForEntity(contextRelativePath(path), String.class);
        assertEquals(status, response.getStatusCode(), response.getBody());
        assertEquals(code, mapper.readTree(response.getBody()).path("error").path("code").asText());
    }

    private JsonNode awaitAnalysis(UUID id) throws Exception {
        long until = System.nanoTime() + Duration.ofSeconds(10).toNanos();
        JsonNode result;
        do {
            result = getJson("/api/v1/analyses/" + id);
            if ("failed".equals(result.path("status").asText())) return result;
            Thread.sleep(100);
        } while (System.nanoTime() < until);
        fail("Analysis job did not reach a terminal state");
        return result;
    }

    private long count(String table) {
        return jdbc.queryForObject("SELECT count(*) FROM " + table, Long.class);
    }

    private String contextRelativePath(String publicApiPath) {
        assertTrue(publicApiPath.startsWith(API_PREFIX + "/"), "Expected a public API path");
        return publicApiPath.substring(API_PREFIX.length());
    }

    private boolean containsRun(JsonNode recent, UUID runId) {
        for (JsonNode entry : recent) if (runId.toString().equals(entry.path("runId").asText())) return true;
        return false;
    }
}
