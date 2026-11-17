package org.neuroanvesha.integration;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.net.URI;
import java.net.URISyntaxException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import org.flywaydb.core.Flyway;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.io.TempDir;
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
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.boot.test.context.SpringBootTest.WebEnvironment.RANDOM_PORT;

/** Runs only against an explicitly configured, disposable PostgreSQL database. */
@SpringBootTest(webEnvironment = RANDOM_PORT)
class PostgresPersistenceIntegrationTest {
    private static final String API_PREFIX = "/api/v1";
    private static final String STORAGE_ROOT = Path.of("target", "postgres-integration-mri").toAbsolutePath().toString();
    private static final byte[] PNG_SIGNATURE = new byte[] {(byte) 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};

    @DynamicPropertySource
    static void databaseProperties(DynamicPropertyRegistry properties) {
        String testDatabaseUrl = validateTestDatabaseUrl(System.getenv("TEST_DATABASE_URL"));
        properties.add("spring.datasource.url", () -> testDatabaseUrl);
        properties.add("spring.datasource.username", () -> System.getenv("TEST_DATABASE_USERNAME"));
        properties.add("spring.datasource.password", () -> System.getenv("TEST_DATABASE_PASSWORD"));
        properties.add("neuroanvesha.storage.root", () -> STORAGE_ROOT);
        // Keep the oversize request small while exercising the configured servlet limit handler.
        properties.add("spring.servlet.multipart.max-file-size", () -> "1MB");
        properties.add("spring.servlet.multipart.max-request-size", () -> "2MB");
    }

    static String validateTestDatabaseUrl(String value) {
        if (value == null || value.isBlank()) {
            throw new IllegalStateException("TEST_DATABASE_URL is required and must identify the disposable local test database.");
        }
        try {
            if (!value.startsWith("jdbc:postgresql://")) throw new IllegalArgumentException();
            URI uri = new URI(value.substring("jdbc:".length()));
            String host = uri.getHost();
            if (host != null && host.startsWith("[") && host.endsWith("]")) host = host.substring(1, host.length() - 1);
            boolean allowedHost = host != null && Set.of("localhost", "127.0.0.1", "::1").contains(host.toLowerCase(java.util.Locale.ROOT));
            if (!"postgresql".equalsIgnoreCase(uri.getScheme())
                    || uri.getUserInfo() != null || uri.getQuery() != null || uri.getFragment() != null
                    || !allowedHost || uri.getPort() != 5432
                    || !"/neuroanvesha_demo_test".equals(uri.getRawPath())) {
                throw new IllegalArgumentException();
            }
            return value;
        } catch (URISyntaxException | IllegalArgumentException ex) {
            throw new IllegalStateException("TEST_DATABASE_URL must target localhost:5432/neuroanvesha_demo_test with no embedded credentials or URL options.");
        }
    }

    static Path resolveContainedStorageFile(Path configuredRoot, String storageKey) throws java.io.IOException {
        if (configuredRoot == null || storageKey == null || storageKey.isBlank()) {
            throw new IllegalArgumentException("A storage root and non-empty storage key are required.");
        }
        Path configured = configuredRoot.toAbsolutePath().normalize();
        if (!Files.exists(configured, LinkOption.NOFOLLOW_LINKS)) throw new java.nio.file.NoSuchFileException(configured.toString());
        Path realRoot = configured.toRealPath();
        if (!Files.isDirectory(realRoot)) throw new java.io.IOException("Configured MRI storage root is not a directory.");
        Path key = Path.of(storageKey);
        if (key.isAbsolute()) throw new IllegalArgumentException("Storage key must be relative to the configured MRI storage root.");
        Path target = realRoot.resolve(key).normalize();
        if (!target.startsWith(realRoot) || target.equals(realRoot)) {
            throw new IllegalArgumentException("Storage key escapes the configured MRI storage root.");
        }

        Path existingParent = target.getParent();
        while (existingParent != null && !Files.exists(existingParent, LinkOption.NOFOLLOW_LINKS)) existingParent = existingParent.getParent();
        if (existingParent == null) throw new java.io.IOException("Could not establish the storage target's containing directory.");
        Path realParent = existingParent.toRealPath();
        if (!realParent.startsWith(realRoot)) throw new IllegalArgumentException("Storage target parent resolves outside the configured MRI storage root.");
        return target;
    }

    static boolean deleteContainedStorageFile(Path configuredRoot, String storageKey) throws java.io.IOException {
        Path target = resolveContainedStorageFile(configuredRoot, storageKey);
        // deleteIfExists removes a leaf symlink itself and does not follow its target.
        return Files.deleteIfExists(target);
    }

    @Autowired TestRestTemplate http;
    @Autowired JdbcTemplate jdbc;
    @Autowired ObjectMapper mapper;
    @Autowired Flyway flyway;
    @Autowired PlatformTransactionManager transactionManager;

    private String namespace;
    private String patientIdentifier;
    private String modelName;
    private String experimentName;
    private String scanFilename;
    private String followUpFilename;
    private UUID patientId;
    private UUID modelId;
    private UUID experimentId;
    private UUID scanId;
    private UUID followUpScanId;
    private UUID runId;
    private UUID invalidForeignKeyScanId;
    private UUID invalidStatusJobId;

    @BeforeEach
    void initializeFixtureIdentifiers() {
        namespace = UUID.randomUUID().toString();
        patientIdentifier = "IT-" + namespace;
        modelName = "integration-model-" + namespace;
        experimentName = "integration-" + namespace;
        scanFilename = "synthetic-" + namespace + ".png";
        followUpFilename = "follow-up-" + namespace + ".png";
    }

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

        JsonNode patient = postJson("/api/v1/patients", "{\"patientIdentifier\":\"" + patientIdentifier + "\"}", HttpStatus.OK);
        patientId = UUID.fromString(patient.path("id").asText());
        assertEquals(patientIdentifier, getJson("/api/v1/patients/" + patientId).path("patientIdentifier").asText());
        assertEquals(1, getJson("/api/v1/patients?search=" + patientIdentifier).path("items").size());
        assertPostError("/api/v1/patients", "{\"patientIdentifier\":\"" + patientIdentifier + "\"}", HttpStatus.CONFLICT, "DUPLICATE_RESOURCE");
        assertPostError("/api/v1/patients", "{\"patientIdentifier\":\"x\"}", HttpStatus.BAD_REQUEST, "VALIDATION_ERROR");
        assertGetError("/api/v1/patients/" + UUID.randomUUID(), HttpStatus.NOT_FOUND, "NOT_FOUND");

        byte[] png = new byte[32];
        System.arraycopy(PNG_SIGNATURE, 0, png, 0, PNG_SIGNATURE.length);
        assertUploadError(new byte[] {1, 2, 3, 4, 5, 6, 7, 8}, "bad.png", patientId, HttpStatus.BAD_REQUEST, "INVALID_REQUEST");
        assertUploadError(png, "orphan.png", UUID.randomUUID(), HttpStatus.NOT_FOUND, "NOT_FOUND");
        JsonNode scan = upload(png, scanFilename, patientId);
        scanId = UUID.fromString(scan.path("id").asText());
        assertEquals(scanId, UUID.fromString(getJson("/api/v1/scans/" + scanId).path("id").asText()));
        String storageKey = jdbc.queryForObject("SELECT storage_key FROM mri_scans WHERE id=?", String.class, scanId);
        assertArrayEquals(png, Files.readAllBytes(Path.of(STORAGE_ROOT, storageKey)));
        assertEquals("image/png", jdbc.queryForObject("SELECT mime_type FROM mri_scans WHERE id=?", String.class, scanId));
        byte[] tooLarge = new byte[1024 * 1024 + 1];
        System.arraycopy(PNG_SIGNATURE, 0, tooLarge, 0, PNG_SIGNATURE.length);
        assertUploadError(tooLarge, "large.png", patientId, HttpStatus.PAYLOAD_TOO_LARGE, "FILE_TOO_LARGE");

        modelId = createModel();
        JsonNode experiment = postJson("/api/v1/experiments",
                "{\"name\":\"" + experimentName + "\",\"status\":\"completed\",\"modelVersionId\":\"" + modelId + "\",\"datasetReference\":\"synthetic-fixture\",\"resultType\":\"demo\",\"configuration\":{\"seed\":17},\"hardware\":{\"accelerator\":\"test\"},\"benchmark\":{\"split\":\"test\"},\"metrics\":[{\"name\":\"accuracy\",\"value\":0.75,\"unit\":\"fraction\"}]}", HttpStatus.OK);
        experimentId = UUID.fromString(experiment.path("id").asText());
        JsonNode retrievedExperiment = getJson("/api/v1/experiments/" + experimentId);
        assertEquals(1, retrievedExperiment.path("metrics").size());
        assertEquals(17, retrievedExperiment.path("configuration").path("seed").asInt());
        assertTrue(getJson("/api/v1/experiments").path("items").toString().contains(experimentId.toString()));
        assertEquals(experimentsBefore + 1, count("experiments"));
        assertPostError("/api/v1/experiments",
                "{\"name\":\"public-verified\",\"status\":\"completed\",\"modelVersionId\":\"" + modelId + "\",\"datasetReference\":\"synthetic\",\"resultType\":\"verified\",\"metrics\":[{\"name\":\"accuracy\",\"value\":1,\"unit\":\"fraction\"}]}", HttpStatus.FORBIDDEN, "FORBIDDEN");

        // Check PostgreSQL constraints directly, independently of API-level reference checks.
        invalidForeignKeyScanId = UUID.randomUUID();
        String invalidForeignKeyStorageKey = "fk-test-" + UUID.randomUUID();
        assertThrows(org.springframework.dao.DataIntegrityViolationException.class, () -> jdbc.update(
                "INSERT INTO mri_scans(id,patient_id,original_filename,modality,mime_type,storage_key) VALUES (?,?,?,'MRI','image/png',?)",
                invalidForeignKeyScanId, UUID.randomUUID(), "fk-test-" + namespace + ".png", invalidForeignKeyStorageKey));
        invalidStatusJobId = UUID.randomUUID();
        assertThrows(org.springframework.dao.DataIntegrityViolationException.class, () -> jdbc.update(
                "INSERT INTO analysis_jobs(id,scan_id,model_version_id,status) VALUES (?,?,?,'invented')",
                invalidStatusJobId, scanId, modelId));

        JsonNode submitted = postJson("/api/v1/analyses", "{\"studyId\":\"" + scanId + "\",\"modelVersionId\":\"" + modelId + "\"}", HttpStatus.ACCEPTED);
        runId = UUID.fromString(submitted.path("runId").asText());
        JsonNode analysis = awaitAnalysis(runId);
        assertEquals("failed", analysis.path("status").asText());
        assertEquals("ANALYSIS_PROVIDER_UNAVAILABLE", analysis.path("error").path("code").asText());
        assertTrue(analysis.path("result").isMissingNode() || analysis.path("result").isNull());
        assertEquals(0, jdbc.queryForObject("SELECT count(*) FROM predictions WHERE analysis_job_id=?", Integer.class, runId));
        assertEquals("failed", jdbc.queryForObject("SELECT status FROM analysis_jobs WHERE id=?", String.class, runId));
        assertNotNull(jdbc.queryForObject("SELECT started_at FROM analysis_jobs WHERE id=?", java.sql.Timestamp.class, runId));

        JsonNode followUp = upload(png, followUpFilename, patientId);
        followUpScanId = UUID.fromString(followUp.path("id").asText());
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
        JsonNode model = postJson("/api/v1/models", "{\"name\":\"" + modelName + "\",\"version\":\"1\",\"architecture\":\"fixture\",\"checkpointReference\":\"not-loaded\",\"preprocessingVersion\":\"fixture-v1\",\"classMapping\":{\"No Tumor\":\"0\",\"Tumor\":\"1\"}}", HttpStatus.OK);
        UUID createdModelId = UUID.fromString(model.path("id").asText());
        assertTrue(getJson("/api/v1/models").path("items").toString().contains(createdModelId.toString()));
        return createdModelId;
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

    /** Removes only rows and files attributable to this test's random namespace. */
    @AfterEach
    void cleanTestFixtures() throws Exception {
        Set<UUID> patientIds = new LinkedHashSet<>();
        addIfPresent(patientIds, patientId);
        patientIds.addAll(findIds("SELECT id FROM patients WHERE patient_identifier=?", patientIdentifier));

        Set<UUID> modelIds = new LinkedHashSet<>();
        addIfPresent(modelIds, modelId);
        modelIds.addAll(findIds("SELECT id FROM model_versions WHERE name=? AND version=?", modelName, "1"));

        Set<UUID> scanIds = new LinkedHashSet<>();
        addIfPresent(scanIds, scanId);
        addIfPresent(scanIds, followUpScanId);
        addIfPresent(scanIds, invalidForeignKeyScanId);
        scanIds.addAll(findIds("SELECT id FROM mri_scans WHERE original_filename IN (?,?)", scanFilename, followUpFilename));

        Set<UUID> experimentIds = new LinkedHashSet<>();
        addIfPresent(experimentIds, experimentId);
        experimentIds.addAll(findIds("SELECT id FROM experiments WHERE name=?", experimentName));

        Set<UUID> jobIds = new LinkedHashSet<>();
        addIfPresent(jobIds, runId);
        addIfPresent(jobIds, invalidStatusJobId);
        for (UUID id : scanIds) {
            jobIds.addAll(findIds("SELECT id FROM analysis_jobs WHERE scan_id=?", id));
        }

        waitForFixtureJobsToFinish(jobIds);
        List<String> ownedFiles = findOwnedScanFiles(scanIds);

        TransactionTemplate transaction = new TransactionTemplate(transactionManager);
        transaction.executeWithoutResult(status -> {
            for (UUID id : experimentIds) jdbc.update("DELETE FROM experiment_metrics WHERE experiment_id=?", id);
            for (UUID id : experimentIds) jdbc.update("DELETE FROM experiments WHERE id=?", id);
            for (UUID id : jobIds) jdbc.update("DELETE FROM predictions WHERE analysis_job_id=?", id);
            for (UUID id : jobIds) jdbc.update("DELETE FROM analysis_jobs WHERE id=?", id);
            for (UUID id : scanIds) jdbc.update("DELETE FROM mri_scans WHERE id=?", id);
            for (UUID id : modelIds) jdbc.update("DELETE FROM model_versions WHERE id=?", id);
            for (UUID id : patientIds) jdbc.update("DELETE FROM patients WHERE id=?", id);
        });

        for (String key : ownedFiles) {
            try {
                resolveContainedStorageFile(Path.of(STORAGE_ROOT), key);
            } catch (java.io.IOException | IllegalArgumentException ex) {
                throw new IllegalStateException("Refusing file cleanup because storage containment cannot be verified for every fixture upload.", ex);
            }
        }
        for (String key : ownedFiles) {
            try {
                deleteContainedStorageFile(Path.of(STORAGE_ROOT), key);
            } catch (java.io.IOException | IllegalArgumentException ex) {
                throw new IllegalStateException("Refusing to delete a test upload whose storage containment cannot be verified.", ex);
            }
        }
        verifyRowsRemoved("experiment_metrics", "experiment_id", experimentIds);
        verifyRowsRemoved("experiments", "id", experimentIds);
        verifyRowsRemoved("predictions", "analysis_job_id", jobIds);
        verifyRowsRemoved("analysis_jobs", "id", jobIds);
        verifyRowsRemoved("mri_scans", "id", scanIds);
        verifyRowsRemoved("model_versions", "id", modelIds);
        verifyRowsRemoved("patients", "id", patientIds);
        for (String key : ownedFiles) {
            Path file;
            try {
                file = resolveContainedStorageFile(Path.of(STORAGE_ROOT), key);
            } catch (java.nio.file.NoSuchFileException ex) {
                continue;
            } catch (java.io.IOException | IllegalArgumentException ex) {
                throw new IllegalStateException("Could not verify removal of a test upload safely.", ex);
            }
            assertFalse(Files.exists(file, LinkOption.NOFOLLOW_LINKS), "owned test upload should be removed: " + file.getFileName());
        }
    }

    private Set<UUID> findIds(String sql, Object... args) {
        return new LinkedHashSet<>(jdbc.query(sql, (rs, row) -> rs.getObject(1, UUID.class), args));
    }

    private void addIfPresent(Set<UUID> ids, UUID id) {
        if (id != null) ids.add(id);
    }

    private List<String> findOwnedScanFiles(Set<UUID> scanIds) {
        Path root = Path.of(STORAGE_ROOT).toAbsolutePath().normalize();
        List<String> files = new ArrayList<>();
        if (!Files.exists(root, LinkOption.NOFOLLOW_LINKS)) return files;
        for (UUID id : scanIds) {
            List<String> storageKeys = jdbc.query("SELECT storage_key FROM mri_scans WHERE id=?",
                    (rs, row) -> rs.getString(1), id);
            for (String key : storageKeys) {
                try {
                    resolveContainedStorageFile(root, key);
                } catch (java.io.IOException | IllegalArgumentException ex) {
                    throw new IllegalStateException("Refusing to clean a test upload whose storage containment cannot be verified.", ex);
                }
                files.add(key);
            }
        }
        return files;
    }

    private void waitForFixtureJobsToFinish(Set<UUID> jobIds) throws InterruptedException {
        long deadline = System.nanoTime() + Duration.ofSeconds(20).toNanos();
        while (true) {
            boolean allTerminal = true;
            for (UUID id : jobIds) {
                List<String> states = jdbc.query("SELECT status FROM analysis_jobs WHERE id=?",
                        (rs, row) -> rs.getString(1), id);
                if (!states.isEmpty() && Set.of("queued", "running").contains(states.get(0))) {
                    allTerminal = false;
                    break;
                }
            }
            if (allTerminal) return;
            if (System.nanoTime() >= deadline) {
                throw new IllegalStateException("Refusing to delete scan/model fixtures while an analysis job is still active.");
            }
            Thread.sleep(50);
        }
    }

    private void verifyRowsRemoved(String table, String column, Set<UUID> ids) {
        for (UUID id : ids) {
            Integer remaining = jdbc.queryForObject("SELECT count(*) FROM " + table + " WHERE " + column + "=?", Integer.class, id);
            assertEquals(0, remaining, "test fixture remains in " + table + " for id " + id);
        }
    }
}

/** Focused safety checks; deliberately has no Spring context or database dependency. */
class PostgresPersistenceSafetyTest {
    @Test
    void acceptsOnlyTheDedicatedLocalTestDatabaseUrl() {
        assertEquals("jdbc:postgresql://localhost:5432/neuroanvesha_demo_test",
                PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(
                        "jdbc:postgresql://localhost:5432/neuroanvesha_demo_test"));
        assertEquals("jdbc:postgresql://[::1]:5432/neuroanvesha_demo_test",
                PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(
                        "jdbc:postgresql://[::1]:5432/neuroanvesha_demo_test"));
    }

    @Test
    void rejectsProductionLikeHostBeforeDatasourcePropertiesAreRegistered() {
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(
                "jdbc:postgresql://db.production.example:5432/neuroanvesha_demo_test"));
    }

    @Test
    void rejectsUnexpectedDatabaseAndPort() {
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(
                "jdbc:postgresql://localhost:5432/neuroanvesha"));
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(
                "jdbc:postgresql://127.0.0.1:5433/neuroanvesha_demo_test"));
    }

    @Test
    void rejectsMissingAndMalformedDatabaseConfiguration() {
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(null));
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl(" "));
        assertThrows(IllegalStateException.class, () -> PostgresPersistenceIntegrationTest.validateTestDatabaseUrl("not-a-jdbc-url"));
    }

    @Test
    void rejectsTraversalOutsideStorageRoot(@TempDir Path temp) throws Exception {
        Path root = Files.createDirectory(temp.resolve("storage"));
        assertThrows(IllegalArgumentException.class,
                () -> PostgresPersistenceIntegrationTest.resolveContainedStorageFile(root, "../outside.png"));
    }

    @Test
    void rejectsParentSymlinkThatResolvesOutsideStorageRoot(@TempDir Path temp) throws Exception {
        Path root = Files.createDirectory(temp.resolve("storage"));
        Path outside = Files.createDirectory(temp.resolve("outside"));
        try {
            Files.createSymbolicLink(root.resolve("linked-parent"), outside);
        } catch (UnsupportedOperationException | java.io.IOException | SecurityException ex) {
            Assumptions.assumeTrue(false, "Symbolic links are unavailable in this test environment.");
        }
        assertThrows(IllegalArgumentException.class,
                () -> PostgresPersistenceIntegrationTest.resolveContainedStorageFile(root, "linked-parent/image.png"));
    }

    @Test
    void deletesLeafSymlinkWithoutFollowingItsTarget(@TempDir Path temp) throws Exception {
        Path root = Files.createDirectory(temp.resolve("storage"));
        Path externalFile = Files.writeString(temp.resolve("external.png"), "outside-root");
        Path leafLink = root.resolve("fixture.png");
        try {
            Files.createSymbolicLink(leafLink, externalFile);
        } catch (UnsupportedOperationException | java.io.IOException | SecurityException ex) {
            Assumptions.assumeTrue(false, "Symbolic links are unavailable in this test environment.");
        }

        assertTrue(PostgresPersistenceIntegrationTest.deleteContainedStorageFile(root, "fixture.png"));
        assertFalse(Files.exists(leafLink, LinkOption.NOFOLLOW_LINKS));
        assertEquals("outside-root", Files.readString(externalFile));
    }

    @Test
    void missingStorageFileIsAHarmlessNoOp(@TempDir Path temp) throws Exception {
        Path root = Files.createDirectory(temp.resolve("storage"));
        assertFalse(PostgresPersistenceIntegrationTest.deleteContainedStorageFile(root, "missing.png"));
    }
}
