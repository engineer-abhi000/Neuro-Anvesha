package org.neuroanvesha.analysis;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import java.time.Instant;
import java.util.*;
import org.neuroanvesha.api.ApiException;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.scheduling.annotation.Async;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionSynchronization;
import org.springframework.transaction.support.TransactionSynchronizationManager;
import org.springframework.web.bind.annotation.*;
import org.neuroanvesha.scan.ScanInferenceInputService;
import org.neuroanvesha.scan.StoredScanImage;

record AnalysisRequest(@NotNull UUID studyId, @NotNull UUID modelVersionId) {}
record ClassScore(@com.fasterxml.jackson.annotation.JsonProperty("class") String classLabel, double score) {}
record PredictionResponse(String predictedClass, double confidence, List<ClassScore> classScores) {}
record AnalysisResponse(UUID runId, UUID studyId, UUID modelVersionId, String status, Instant createdAt, Instant completedAt, PredictionResponse result, Map<String,String> error) {}
@RestController
class AnalysisController {
    private final AnalysisService service;
    AnalysisController(AnalysisService service){this.service=service;}
    @PostMapping({"/analyses","/classifications"}) @ResponseStatus(HttpStatus.ACCEPTED) AnalysisResponse create(@Valid @RequestBody AnalysisRequest request){return service.create(request);}
    @GetMapping({"/analyses/{id}","/classifications/{id}"}) AnalysisResponse get(@PathVariable UUID id){return service.get(id);}
}
@org.springframework.stereotype.Service
class AnalysisService {
    private final JdbcTemplate jdbc; private final AnalysisWorker worker;
    AnalysisService(JdbcTemplate jdbc,AnalysisWorker worker){this.jdbc=jdbc;this.worker=worker;}
    @Transactional AnalysisResponse create(AnalysisRequest request){
        if(jdbc.queryForObject("SELECT count(*) FROM mri_scans WHERE id=?",Integer.class,request.studyId())==0)throw ApiException.notFound("MRI scan was not found.");
        if(jdbc.queryForObject("SELECT count(*) FROM model_versions WHERE id=? AND status='active'",Integer.class,request.modelVersionId())==0)throw ApiException.notFound("Active model version was not found.");
        UUID id=UUID.randomUUID();
        AnalysisResponse response=jdbc.queryForObject("INSERT INTO analysis_jobs(id,scan_id,model_version_id,status) VALUES (?,?,?,'queued') RETURNING id,scan_id,model_version_id,status,created_at,completed_at,error_code,error_message",(rs,n)->new AnalysisResponse(rs.getObject(1,UUID.class),rs.getObject(2,UUID.class),rs.getObject(3,UUID.class),rs.getString(4),rs.getTimestamp(5).toInstant(),null,null,null),id,request.studyId(),request.modelVersionId());
        TransactionSynchronizationManager.registerSynchronization(new TransactionSynchronization() {
            @Override public void afterCommit() { worker.execute(id); }
        });
        return response;
    }
    AnalysisResponse get(UUID id){
        return jdbc.query("SELECT j.id,j.scan_id,j.model_version_id,j.status,j.created_at,j.completed_at,j.error_code,j.error_message,p.predicted_class,p.confidence,p.class_probabilities FROM analysis_jobs j LEFT JOIN predictions p ON p.analysis_job_id=j.id WHERE j.id=?",rs->{
            if(!rs.next())throw ApiException.notFound("Analysis run was not found.");
            PredictionResponse prediction=null; String json=rs.getString("class_probabilities");
            if(json!=null)try{List<ClassScore> scores=new ObjectMapper().readValue(json,new TypeReference<>(){});prediction=new PredictionResponse(rs.getString("predicted_class"),rs.getDouble("confidence"),scores);}catch(Exception ignored){}
            Map<String,String> error=rs.getString("error_code")==null?null:Map.of("code",rs.getString("error_code"),"message",rs.getString("error_message"));
            return new AnalysisResponse(rs.getObject("id",UUID.class),rs.getObject("scan_id",UUID.class),rs.getObject("model_version_id",UUID.class),rs.getString("status"),rs.getTimestamp("created_at").toInstant(),rs.getTimestamp("completed_at")==null?null:rs.getTimestamp("completed_at").toInstant(),prediction,error);
        },id);
    }
}
record AnalysisInferenceInput(byte[] imageBytes, String mimeType, UUID modelVersionId,
                              String architecture, Map<String,String> classMapping) {}
interface AnalysisProvider { PredictionResponse classify(AnalysisInferenceInput input); }
class UnconfiguredAnalysisProvider implements AnalysisProvider {
    public PredictionResponse classify(AnalysisInferenceInput input){throw new AnalysisUnavailableException();}
}
class AnalysisUnavailableException extends RuntimeException {}
class AnalysisUnsupportedInputException extends RuntimeException {
    AnalysisUnsupportedInputException(String message) { super(message); }
}
class AnalysisModelIdentityException extends RuntimeException {
    AnalysisModelIdentityException(String message) { super(message); }
}
@Component
class AnalysisWorker {
    private final JdbcTemplate jdbc; private final AnalysisProvider provider; private final ScanInferenceInputService scanInputs; private final ObjectMapper mapper;
    AnalysisWorker(JdbcTemplate jdbc,AnalysisProvider provider,ScanInferenceInputService scanInputs,ObjectMapper mapper){this.jdbc=jdbc;this.provider=provider;this.scanInputs=scanInputs;this.mapper=mapper;}
    @Async("applicationTaskExecutor") public void execute(UUID id){
        try {
            UUID[] refs=jdbc.queryForObject("UPDATE analysis_jobs SET status='running',started_at=now() WHERE id=? AND status='queued' RETURNING scan_id,model_version_id",(rs,n)->new UUID[]{rs.getObject(1,UUID.class),rs.getObject(2,UUID.class)},id);
            if(refs==null)return;
            StoredScanImage image=scanInputs.load(refs[0]);
            ModelInferenceMetadata model=jdbc.query("SELECT architecture,class_mapping FROM model_versions WHERE id=? AND status='active'",rs->{
                if(!rs.next()) return null;
                Map<String,String> mapping;
                try { mapping=mapper.readValue(rs.getString("class_mapping"),mapper.getTypeFactory().constructMapType(Map.class,String.class,String.class)); }
                catch(Exception ex) { mapping=Map.of(); }
                return new ModelInferenceMetadata(rs.getString("architecture"),mapping);
            },refs[1]);
            if(model==null) throw new IllegalStateException("Active model metadata was not found.");
            PredictionResponse result=provider.classify(new AnalysisInferenceInput(image.bytes(),image.mimeType(),refs[1],model.architecture(),model.classMapping()));
            jdbc.update("INSERT INTO predictions(id,analysis_job_id,predicted_class,confidence,class_probabilities) VALUES (?,?,?, ?,?::jsonb)",UUID.randomUUID(),id,result.predictedClass(),result.confidence(),mapper.writeValueAsString(result.classScores()));
            jdbc.update("UPDATE analysis_jobs SET status='succeeded',completed_at=now() WHERE id=?",id);
        } catch(Exception ex){
            String code=ex instanceof AnalysisUnavailableException?"ANALYSIS_PROVIDER_UNAVAILABLE":ex instanceof AnalysisUnsupportedInputException?"ANALYSIS_UNSUPPORTED_INPUT":ex instanceof AnalysisModelIdentityException?"ANALYSIS_MODEL_IDENTITY_MISMATCH":"ANALYSIS_FAILED";
            String message=ex instanceof AnalysisUnavailableException?"The inference service is unavailable; no prediction was generated.":ex instanceof AnalysisUnsupportedInputException?ex.getMessage():ex instanceof AnalysisModelIdentityException?"The inference model identity could not be verified; no prediction was generated.":"The inference provider could not complete this run.";
            jdbc.update("UPDATE analysis_jobs SET status='failed',completed_at=now(),error_code=?,error_message=? WHERE id=?",code,message,id);
        }
    }
}
record ModelInferenceMetadata(String architecture,Map<String,String> classMapping) {}

