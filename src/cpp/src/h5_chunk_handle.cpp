// SỬA (P19): bounded aligned reads; every HDF5 identifier has an exception-safe owner.
#include "h5_chunk_handle.h"
#ifdef H5_USE_HDF5
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <utility>
#include <unordered_set>

namespace pipeline {
namespace {
struct Id {
    hid_t value;
    herr_t (*closer)(hid_t);
    Id(hid_t v,herr_t (*c)(hid_t)):value(v),closer(c) {
        if (v<0) throw std::runtime_error("HDF5 operation failed");
    }
    ~Id() { closer(value); }
    Id(const Id&)=delete;
    Id& operator=(const Id&)=delete;
    operator hid_t() const { return value; }
};
void check(herr_t status) { if (status<0) throw std::runtime_error("HDF5 operation failed"); }
int64_t add(int64_t a,int64_t b) {
    if (a<0 || b<0 || a>INT64_MAX-b) throw std::overflow_error("HDF5 byte count overflow");
    return a+b;
}
int64_t mul(int64_t a,int64_t b) {
    if (a<0 || b<0 || (b && a>INT64_MAX/b)) throw std::overflow_error("HDF5 byte count overflow");
    return a*b;
}
std::vector<hsize_t> dimensions(hid_t ds) {
    Id space(H5Dget_space(ds),H5Sclose);
    int rank=H5Sget_simple_extent_ndims(space);
    if (rank<1 || rank>2) throw std::invalid_argument("dataset rank must be 1 or 2");
    std::vector<hsize_t> dims(rank);
    check(H5Sget_simple_extent_dims(space,dims.data(),nullptr));
    for (auto n:dims) if (n>INT64_MAX) throw std::overflow_error("HDF5 dimension overflow");
    return dims;
}
hid_t open_dataset(hid_t file,const char* name) {
    if (H5Lexists(file,name,H5P_DEFAULT)<=0) return -1;
    H5L_info2_t link{};
    check(H5Lget_info2(file,name,&link,H5P_DEFAULT));
    if (link.type!=H5L_TYPE_HARD) throw std::invalid_argument("external/soft links are not supported");
    Id access(H5Pcreate(H5P_DATASET_ACCESS),H5Pclose);
    check(H5Pset_chunk_cache(access,17,65536,0.0));
    auto ds=H5Dopen2(file,name,access);
    if (ds<0) throw std::invalid_argument("required object is not a dataset");
    return ds;
}
void validate_dataset(hid_t ds,int64_t rows,int64_t columns,bool string=false) {
    if (ds<0) return;
    auto dims=dimensions(ds);
    if (dims[0]!=static_cast<hsize_t>(rows) || dims.size()!=(columns?2:1)
        || (columns && dims[1]!=static_cast<hsize_t>(columns)))
        throw std::invalid_argument("misaligned dataset shape");
    Id type(H5Dget_type(ds),H5Tclose);
    auto cls=H5Tget_class(type); auto size=H5Tget_size(type);
    if (string) {
        if (cls!=H5T_STRING || (!H5Tis_variable_str(type) && (size<1 || size>4096)))
            throw std::invalid_argument("bounded string patch_id required");
    } else if (!((cls==H5T_INTEGER && size<=8) || (cls==H5T_FLOAT && (size==4 || size==8))))
        throw std::invalid_argument("unsupported numeric dtype");
    Id creation(H5Dget_create_plist(ds),H5Pclose);
    if (H5Pget_layout(creation)==H5D_VIRTUAL || H5Pget_external_count(creation)!=0)
        throw std::invalid_argument("self-contained datasets required");
}
void read(hid_t ds,hid_t type,int64_t start,int64_t stop,int64_t columns,void* output) {
    if (start==stop) return;
    hsize_t offset[2]={static_cast<hsize_t>(start),0};
    hsize_t count[2]={static_cast<hsize_t>(stop-start),static_cast<hsize_t>(columns)};
    Id memory(H5Screate_simple(columns?2:1,count,nullptr),H5Sclose),file(H5Dget_space(ds),H5Sclose);
    check(H5Sselect_hyperslab(file,H5S_SELECT_SET,offset,nullptr,count,nullptr));
    check(H5Dread(ds,type,memory,file,H5P_DEFAULT,output));
}
std::vector<int64_t> coordinates(hid_t ds,int64_t start,int64_t stop,int64_t columns) {
    size_t size=static_cast<size_t>(mul(stop-start,columns?columns:1));
    std::vector<int64_t> result(size);
    Id type(H5Dget_type(ds),H5Tclose);
    if (H5Tget_class(type)==H5T_FLOAT) {
        std::vector<double> raw(size); read(ds,H5T_NATIVE_DOUBLE,start,stop,columns,raw.data());
        for (size_t i=0;i<size;++i) {
            double v=raw[i];
            if (!std::isfinite(v) || v<0 || v>=9223372036854775808.0 || v!=std::floor(v))
                throw std::invalid_argument("coordinates must be nonnegative int64 integers");
            result[i]=static_cast<int64_t>(v);
        }
    } else if (H5Tget_sign(type)==H5T_SGN_NONE) {
        std::vector<uint64_t> raw(size); read(ds,H5T_NATIVE_UINT64,start,stop,columns,raw.data());
        for (size_t i=0;i<size;++i) {
            if (raw[i]>INT64_MAX) throw std::invalid_argument("coordinate overflow");
            result[i]=static_cast<int64_t>(raw[i]);
        }
    } else {
        read(ds,H5T_NATIVE_INT64,start,stop,columns,result.data());
        for (auto v:result) if (v<0) throw std::invalid_argument("negative coordinate");
    }
    return result;
}
void validate_id(const std::string& value) {
    if (value.empty() || value.size()>100 || value.find('\0')!=std::string::npos)
        throw std::invalid_argument("patch_id must contain 1..100 UTF-8 bytes without NUL");
    // The binding decodes UTF-8 strictly before publishing any result.
}
int64_t storage_chunk_bytes(hid_t ds) {
    if (ds<0) return 0;
    Id creation(H5Dget_create_plist(ds),H5Pclose);
    if (H5Pget_layout(creation)!=H5D_CHUNKED) return 0;
    hsize_t dims[2]={}; int rank=H5Pget_chunk(creation,2,dims);
    if (rank<1 || rank>2) throw std::invalid_argument("invalid storage chunk rank");
    Id type(H5Dget_type(ds),H5Tclose);
    int64_t bytes=static_cast<int64_t>(H5Tget_size(type));
    for (int i=0;i<rank;++i) {
        if (dims[i]>INT64_MAX) throw std::overflow_error("storage chunk overflow");
        bytes=mul(bytes,static_cast<int64_t>(dims[i]));
    }
    return bytes;
}
struct VlenArena {
    std::unordered_set<void*> pointers;
    size_t limit;
    explicit VlenArena(size_t n):limit(n) { pointers.reserve(n); }
    static void* allocate(size_t size,void* context) noexcept {
        auto& arena=*static_cast<VlenArena*>(context);
        if (size>101 || arena.pointers.size()>=arena.limit) return nullptr;
        void* ptr=std::malloc(size);
        if (ptr) {
            try { arena.pointers.insert(ptr); }
            catch (...) { std::free(ptr); return nullptr; }
        }
        return ptr;
    }
    static void release(void* ptr,void* context) noexcept {
        auto& arena=*static_cast<VlenArena*>(context);
        if (arena.pointers.erase(ptr)) std::free(ptr);
    }
    ~VlenArena() { for (void* ptr:pointers) std::free(ptr); }
};
} // namespace

H5ChunkHandle::H5ChunkHandle(const char* path,const char* dataset,const char* id_stem) {
    try {
        if (!path || !*path || !dataset || !*dataset || std::strchr(dataset,'/'))
            throw std::invalid_argument("path and root dataset name required");
        std::string p(path); auto sep=p.find_last_of("/\\");
        auto name=p.substr(sep==std::string::npos?0:sep+1);
        file_stem_=id_stem?std::string(id_stem):name.substr(0,name.find_last_of('.'));
        Id access(H5Pcreate(H5P_FILE_ACCESS),H5Pclose);
        H5AC_cache_config_t config{}; config.version=H5AC__CURR_CACHE_CONFIG_VERSION;
        check(H5Pget_mdc_config(access,&config));
        config.set_initial_size=true; config.initial_size=2097152;
        config.max_size=2097152; config.min_size=1048576;
        config.incr_mode=H5C_incr__off; config.flash_incr_mode=H5C_flash_incr__off; config.decr_mode=H5C_decr__off;
        check(H5Pset_mdc_config(access,&config));
        file_id_=H5Fopen(path,H5F_ACC_RDONLY,access);
        if (file_id_<0) throw std::runtime_error("cannot open read-only HDF5 source");
        unsigned intent=0; check(H5Fget_intent(file_id_,&intent));
        if (intent!=H5F_ACC_RDONLY) throw std::invalid_argument("source has an active writable handle");
        dataset_id_=open_dataset(file_id_,dataset);
        if (dataset_id_<0) throw std::invalid_argument("features dataset missing");
        auto dims=dimensions(dataset_id_);
        if (dims.size()!=2 || dims[1]==0) throw std::invalid_argument("features must be (N,D), D>0");
        shape_={static_cast<int64_t>(dims[0]),static_cast<int64_t>(dims[1]),false,false,false};
        coords_dataset_id_=open_dataset(file_id_,"coords");
        x_dataset_id_=open_dataset(file_id_,"x"); y_dataset_id_=open_dataset(file_id_,"y");
        patch_id_dataset_id_=open_dataset(file_id_,"patch_id");
        has_coords_schema_=coords_dataset_id_>=0; has_xy_schema_=x_dataset_id_>=0 && y_dataset_id_>=0;
        has_patch_id_schema_=patch_id_dataset_id_>=0;
        if ((x_dataset_id_>=0)!=(y_dataset_id_>=0) || (!has_coords_schema_ && !has_xy_schema_))
            throw std::invalid_argument("aligned coordinates required");
        validate_dataset(dataset_id_,shape_.n_rows,shape_.dim);
        { Id type(H5Dget_type(dataset_id_),H5Tclose);
          if (H5Tget_class(type)!=H5T_FLOAT) throw std::invalid_argument("floating features required"); }
        validate_dataset(coords_dataset_id_,shape_.n_rows,2);
        validate_dataset(x_dataset_id_,shape_.n_rows,0); validate_dataset(y_dataset_id_,shape_.n_rows,0);
        validate_dataset(patch_id_dataset_id_,shape_.n_rows,0,true);
        for (const char* key:{"n_patches","committed_rows","feat_dim"}) if (H5Aexists(file_id_,key)>0) {
            Id attr(H5Aopen(file_id_,key,H5P_DEFAULT),H5Aclose),space(H5Aget_space(attr),H5Sclose),type(H5Aget_type(attr),H5Tclose);
            if (H5Sget_simple_extent_type(space)!=H5S_SCALAR || H5Tget_class(type)!=H5T_INTEGER)
                throw std::invalid_argument("invalid committed shape metadata");
            int64_t value=-1; check(H5Aread(attr,H5T_NATIVE_INT64,&value));
            if (value!=(std::strcmp(key,"feat_dim")==0?shape_.dim:shape_.n_rows))
                throw std::invalid_argument("uncommitted or inconsistent shape metadata");
        }
        if ((H5Aexists(file_id_,"generation")>0 || H5Aexists(file_id_,"checkpoint_generation")>0)
            && H5Aexists(file_id_,"committed_rows")<=0)
            throw std::invalid_argument("generation missing committed_rows");
        shape_.has_coords=has_coords_schema_; shape_.has_xy=has_xy_schema_; shape_.has_patch_id=has_patch_id_schema_;
    } catch (...) { close(); throw; }
}
void H5ChunkHandle::close() noexcept {
    for (hid_t* id:{&patch_id_dataset_id_,&coords_dataset_id_,&y_dataset_id_,&x_dataset_id_,&dataset_id_}) {
        if (*id>=0) H5Dclose(*id);
        *id=-1;
    }
    if (file_id_>=0) H5Fclose(file_id_);
    file_id_=-1;
}
H5ChunkHandle::~H5ChunkHandle() { close(); }
H5ChunkHandle::H5ChunkHandle(H5ChunkHandle&& other) noexcept { *this=std::move(other); }
H5ChunkHandle& H5ChunkHandle::operator=(H5ChunkHandle&& other) noexcept {
    if (this!=&other) {
        close();
        file_id_=std::exchange(other.file_id_,-1); dataset_id_=std::exchange(other.dataset_id_,-1);
        coords_dataset_id_=std::exchange(other.coords_dataset_id_,-1);
        x_dataset_id_=std::exchange(other.x_dataset_id_,-1); y_dataset_id_=std::exchange(other.y_dataset_id_,-1);
        patch_id_dataset_id_=std::exchange(other.patch_id_dataset_id_,-1);
        shape_=other.shape_; file_stem_=std::move(other.file_stem_);
        has_coords_schema_=other.has_coords_schema_; has_xy_schema_=other.has_xy_schema_; has_patch_id_schema_=other.has_patch_id_schema_;
    }
    return *this;
}
ShapeInfo H5ChunkHandle::probe_shape() const {
    if (dataset_id_<0) throw std::runtime_error("closed HDF5 handle");
    return shape_;
}
void H5ChunkHandle::validate_range(int64_t start,int64_t stop) const {
    if (dataset_id_<0) throw std::runtime_error("closed HDF5 handle");
    if (start<0 || stop<start || stop>shape_.n_rows) throw std::out_of_range("invalid HDF5 row range");
}
int64_t H5ChunkHandle::estimate_chunk_bytes(int64_t start,int64_t stop,bool include_features) const {
    validate_range(start,stop);
    int64_t row_bytes=2048;
    if (include_features) row_bytes=add(row_bytes,mul(shape_.dim,16));
    if (patch_id_dataset_id_>=0) {
        Id type(H5Dget_type(patch_id_dataset_id_),H5Tclose);
        row_bytes=add(row_bytes,mul(static_cast<int64_t>(H5Tget_size(type)),2));
    }
    int64_t storage=0;
    for (auto id:{coords_dataset_id_,x_dataset_id_,y_dataset_id_,patch_id_dataset_id_}) storage=add(storage,storage_chunk_bytes(id));
    if (include_features) storage=add(storage,storage_chunk_bytes(dataset_id_));
    return add(add(8*1024*1024,mul(storage,3)),mul(stop-start,row_bytes));
}
AlignedChunk H5ChunkHandle::read_aligned_chunk(int64_t start,int64_t stop) {
    return read_aligned_chunk(start,stop,true,64*1024*1024,0);
}
AlignedChunk H5ChunkHandle::read_aligned_chunk(int64_t start,int64_t stop,bool include_features,int64_t budget_bytes,int64_t live_bytes) {
    if (budget_bytes<=0 || live_bytes<0) throw std::invalid_argument("positive budget and nonnegative live bytes required");
    auto estimate=estimate_chunk_bytes(start,stop,include_features);
    if (live_bytes>budget_bytes || estimate>budget_bytes-live_bytes) throw std::length_error("TaskTooLarge: aligned chunk exceeds hard memory budget");
    AlignedChunk chunk; chunk.start=start; chunk.stop=stop; const auto n=stop-start;
    if (include_features) {
        chunk.features.resize(static_cast<size_t>(mul(n,shape_.dim)));
        read(dataset_id_,H5T_NATIVE_FLOAT,start,stop,shape_.dim,chunk.features.data());
    }
    if (has_coords_schema_) chunk.coords=coordinates(coords_dataset_id_,start,stop,2);
    else chunk.coords.resize(static_cast<size_t>(mul(n,2)));
    if (has_xy_schema_) {
        auto x=coordinates(x_dataset_id_,start,stop,0),y=coordinates(y_dataset_id_,start,stop,0);
        for (int64_t i=0;i<n;++i) {
            if (has_coords_schema_ && (chunk.coords[2*i]!=x[i] || chunk.coords[2*i+1]!=y[i])) throw std::invalid_argument("coords and x/y disagree");
            chunk.coords[2*i]=x[i]; chunk.coords[2*i+1]=y[i];
        }
    }
    chunk.x.resize(n); chunk.y.resize(n);
    for (int64_t i=0;i<n;++i) for (int j=0;j<2;++j) {
        int64_t v=chunk.coords[2*i+j]; float f=static_cast<float>(v);
        if (static_cast<double>(f)>=9223372036854775808.0 || static_cast<int64_t>(f)!=v) throw std::invalid_argument("coordinates cannot be represented exactly as float32 x/y");
        (j?chunk.y:chunk.x)[i]=f;
    }
    chunk.patch_id.reserve(n);
    if (patch_id_dataset_id_>=0 && n) {
        Id type(H5Dget_type(patch_id_dataset_id_),H5Tclose);
        if (H5Tis_variable_str(type)>0) {
            VlenArena arena(static_cast<size_t>(n)); Id transfer(H5Pcreate(H5P_DATASET_XFER),H5Pclose);
            check(H5Pset_vlen_mem_manager(transfer,VlenArena::allocate,&arena,VlenArena::release,&arena));
            hsize_t offset[]={static_cast<hsize_t>(start)},count[]={static_cast<hsize_t>(n)};
            Id memory(H5Screate_simple(1,count,nullptr),H5Sclose),file(H5Dget_space(patch_id_dataset_id_),H5Sclose);
            check(H5Sselect_hyperslab(file,H5S_SELECT_SET,offset,nullptr,count,nullptr));
            std::vector<char*> pointers(n,nullptr);
            check(H5Dread(patch_id_dataset_id_,type,memory,file,transfer,pointers.data()));
            for (auto ptr:pointers) { std::string value=ptr?ptr:""; validate_id(value); chunk.patch_id.push_back(std::move(value)); }
            check(H5Treclaim(type,memory,transfer,pointers.data()));
        } else {
            size_t width=H5Tget_size(type); std::vector<char> raw(static_cast<size_t>(mul(n,static_cast<int64_t>(width))));
            read(patch_id_dataset_id_,type,start,stop,0,raw.data());
            for (int64_t i=0;i<n;++i) {
                std::string value(raw.data()+i*width,width);
                while (!value.empty() && value.back()=='\0') value.pop_back();
                validate_id(value); chunk.patch_id.push_back(std::move(value));
            }
        }
    } else if (patch_id_dataset_id_<0) {
        for (int64_t i=start;i<stop;++i) {
            std::ostringstream id; id<<file_stem_<<"_"<<std::setw(6)<<std::setfill('0')<<i;
            auto value=id.str(); validate_id(value); chunk.patch_id.push_back(std::move(value));
        }
    }
    return chunk;
}
} // namespace pipeline
#endif
