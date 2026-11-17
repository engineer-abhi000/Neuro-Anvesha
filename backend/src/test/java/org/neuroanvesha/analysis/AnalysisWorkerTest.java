package org.neuroanvesha.analysis;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.neuroanvesha.scan.ScanInferenceInputService;
import org.neuroanvesha.scan.StoredScanImage;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.ResultSetExtractor;
import org.springframework.jdbc.core.RowMapper;

import static org.junit.jupiter.api.Assertions.*;

class AnalysisWorkerTest {
    private static final String CLAIM_SQL = "UPDATE analysis_jobs SET status='running',started_at=now() WHERE id=? AND status='queued' RETURNING scan_id,model_version_id";
    private static final String MODEL_SQL = "SELECT architecture,class_mapping FROM model_versions WHERE id=? AND status='active'";
    private static final String FAILURE_SQL = "UPDATE analysis_jobs SET status='failed',completed_at=now(),error_code=?,error_message=? WHERE id=?";
    private static final String SUCCESS_SQL = "UPDATE analysis_jobs SET status='succeeded',completed_at=now() WHERE id=?";

    @Test
    void recordsUnavailableInferenceAsFailedWithoutPersistingPrediction() {
        Fixture fixture = new Fixture("image/png");
        AnalysisProvider provider = input -> { throw new AnalysisUnavailableException(); };

        fixture.worker(provider).execute(fixture.jobId);

        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.equals(FAILURE_SQL)
                && call.arguments[0].equals("ANALYSIS_PROVIDER_UNAVAILABLE")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.startsWith("INSERT INTO predictions")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.equals(SUCCESS_SQL)));
    }

    @Test
    void recordsUnsupportedDicomAsFailedWithoutPersistingPrediction() {
        Fixture fixture = new Fixture("application/dicom");
        AnalysisProvider provider = input -> { throw new AnalysisUnsupportedInputException("DICOM inference is not supported; provide a JPEG or PNG image."); };

        fixture.worker(provider).execute(fixture.jobId);

        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.equals(FAILURE_SQL)
                && call.arguments[0].equals("ANALYSIS_UNSUPPORTED_INPUT")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.startsWith("INSERT INTO predictions")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.equals(SUCCESS_SQL)));
    }

    @Test
    void recordsIdentityMismatchWithoutPersistingPrediction() {
        Fixture fixture = new Fixture("image/png");
        AnalysisProvider provider = input -> { throw new AnalysisModelIdentityException("controlled identity mismatch"); };

        fixture.worker(provider).execute(fixture.jobId);

        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.equals(FAILURE_SQL)
                && call.arguments[0].equals("ANALYSIS_MODEL_IDENTITY_MISMATCH")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.startsWith("INSERT INTO predictions")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.equals(SUCCESS_SQL)));
    }

    @Test
    void recordsModelIdentityFailureWithoutPersistingPrediction() {
        Fixture fixture = new Fixture("image/png");
        AnalysisProvider provider = input -> { throw new AnalysisModelIdentityException("controlled identity mismatch"); };

        fixture.worker(provider).execute(fixture.jobId);

        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.equals(FAILURE_SQL)
                && call.arguments[0].equals("ANALYSIS_MODEL_IDENTITY_MISMATCH")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.startsWith("INSERT INTO predictions")));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.equals(SUCCESS_SQL)));
    }

    @Test
    void persistsOnlyValidatedProviderResultAndCompletesJob() {
        Fixture fixture = new Fixture("image/png");
        PredictionResponse result = new PredictionResponse("glioma", 0.7, List.of(
                new ClassScore("glioma", 0.7), new ClassScore("meningioma", 0.1),
                new ClassScore("pituitary_tumor", 0.1), new ClassScore("no_tumor", 0.1)));
        AnalysisProvider provider = input -> result;

        fixture.worker(provider).execute(fixture.jobId);

        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.startsWith("INSERT INTO predictions")));
        assertTrue(fixture.jdbc.calls.stream().anyMatch(call -> call.sql.equals(SUCCESS_SQL)));
        assertTrue(fixture.jdbc.calls.stream().noneMatch(call -> call.sql.equals(FAILURE_SQL)));
    }

    private static final class Fixture {
        final UUID jobId = UUID.randomUUID();
        final UUID scanId = UUID.randomUUID();
        final UUID modelId = UUID.randomUUID();
        final RecordingJdbcTemplate jdbc = new RecordingJdbcTemplate(jobId, scanId, modelId);
        final ScanInferenceInputService scans;
        final String mimeType;

        Fixture(String mimeType) {
            this.mimeType = mimeType;
            this.scans = new ScanInferenceInputService(jdbc, null) {
                @Override public StoredScanImage load(UUID ignored) { return new StoredScanImage(new byte[] {1, 2}, Fixture.this.mimeType); }
            };
        }

        AnalysisWorker worker(AnalysisProvider provider) {
            return new AnalysisWorker(jdbc, provider, scans, new ObjectMapper());
        }
    }

    private static final class RecordingJdbcTemplate extends JdbcTemplate {
        private final UUID jobId, scanId, modelId;
        final List<RecordedCall> calls = new ArrayList<>();

        RecordingJdbcTemplate(UUID jobId, UUID scanId, UUID modelId) {
            this.jobId = jobId; this.scanId = scanId; this.modelId = modelId;
        }

        @Override public <T> T queryForObject(String sql, RowMapper<T> rowMapper, Object... args) {
            if (!CLAIM_SQL.equals(sql) || !jobId.equals(args[0])) throw new AssertionError("Unexpected query: " + sql);
            return (T) new UUID[] {scanId, modelId};
        }

        @Override public <T> T query(String sql, ResultSetExtractor<T> extractor, Object... args) {
            if (!MODEL_SQL.equals(sql) || !modelId.equals(args[0])) throw new AssertionError("Unexpected query: " + sql);
            return (T) new ModelInferenceMetadata("resnet18", Map.of(
                    "glioma", "0", "meningioma", "1", "pituitary_tumor", "2", "no_tumor", "3"));
        }

        @Override public int update(String sql, Object... args) {
            calls.add(new RecordedCall(sql, args));
            return 1;
        }
    }

    private record RecordedCall(String sql, Object[] arguments) {}
}
